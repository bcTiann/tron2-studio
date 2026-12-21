"""Receive the latest synchronized RGB-D samples from the controller's ROS computer."""

import json
import logging
import shlex
import struct
import subprocess
import zlib
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor, wait
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np

from ..client import PROTOCOL_JOINT_NAMES
from .depth_history import Stabilizer
from .vision import NAMES, View

logger = logging.getLogger(__name__)


def command(host):
    worker = Path(__file__).with_name("rgbd_worker.py").read_text()
    script = """source /opt/ros/foxy/setup.bash >&2 || exit 1
for ws in /opt/limx*/setup.bash "$HOME"/*_ws/install/setup.bash; do
    [ ! -f "$ws" ] || source "$ws" >&2
done
export ROS_DOMAIN_ID=0
if [ -r /opt/ros-bringup/fastdds_config.xml ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/ros-bringup/fastdds_config.xml
fi
exec python3 -u -c """ + shlex.quote(worker)
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=4",
        "-o",
        "ServerAliveInterval=2",
        "-o",
        "ServerAliveCountMax=2",
        host,
        "bash -c " + shlex.quote(script),
    ]


def read(pipe, n):
    data = pipe.read(n)
    if len(data) != n:
        raise EOFError("Camera connection ended")
    return data


def receive(pipe):
    (n,) = struct.unpack("!I", read(pipe, 4))
    if not 0 < n <= 65536:
        raise ValueError("Bad RGB-D header size")
    entries = json.loads(read(pipe, n))
    if not isinstance(entries, list) or len(entries) > 3:
        raise ValueError("Invalid camera count")
    packets = {}
    for m in entries:
        if m["name"] not in NAMES or not 0 < m["jpeg"] <= 4000000 or not 0 <= m["depth"] <= 8000000:
            raise ValueError("Invalid camera frame")
        packets[m["name"]] = (m, read(pipe, m["jpeg"]), read(pipe, m["depth"]))
    return packets


@lru_cache(maxsize=6)
def rays(w, h, k, rotation):
    import cv2

    # The published depth image is rectified. RealSense stores R in column-major order.
    basis = np.array(rotation).reshape(3, 3, order="F") @ np.linalg.inv(np.array(k).reshape(3, 3))
    y, x = np.indices((h, w), dtype=np.float32)
    return cv2.transform(np.dstack([x, y]), basis.astype(np.float32))


def unpack_depth(m, raw):
    w, h, step = m["w"], m["h"], m["step"]
    if not (0 < w <= 2048 and 0 < h <= 1536 and 2 * w <= step <= 8192):
        raise ValueError("Depth stride")
    dec = zlib.decompressobj()
    data = dec.decompress(raw, h * step + 1)
    if not dec.eof or len(data) != h * step:
        raise ValueError("Bad depth image")
    d = np.ndarray((h, w), dtype=">u2" if m["big"] else "<u2", buffer=data, strides=(step, 2))
    return np.ascontiguousarray(d, dtype=np.uint16)


def align(m, raw, K, shape):
    return align_depth(m, unpack_depth(m, raw), K, shape)


def align_depth(m, d, K, shape):
    xyz = rays(m["w"], m["h"], tuple(m["k"]), tuple(m["rot"]))
    tx, ty, tz = m["trans"]
    z = xyz[:, :, 2] * d + np.float32(1000 * tz)
    scale = 1 / np.maximum(z, 1)

    def coordinate(i, t):
        f, c = K[i, i], K[i, 2]
        return np.rint(
            (xyz[:, :, i] * d + np.float32(t * 1000)) * scale * np.float32(f) + np.float32(c)
        ).astype(np.int32)

    u, v = coordinate(0, tx), coordinate(1, ty)
    rows, cols = shape
    ok = (d > 0) & (z > 35) & (z <= 2000) & (u >= 0) & (v >= 0) & (u < cols) & (v < rows)
    # Z buffer selects the closest surface when several depth pixels hit one colour pixel.
    out = np.full(shape, np.inf, np.float32)
    np.minimum.at(out.ravel(), (v * cols + u)[ok], z[ok])
    out[~np.isfinite(out)] = 0
    return out * 0.001


@lru_cache(maxsize=4)
def rectification(size, k, d):
    import cv2

    K = np.array(k).reshape(3, 3)
    return cv2.initUndistortRectifyMap(K, np.array(d), None, K, size, cv2.CV_16SC2)


class SensorDepth(SimpleNamespace):
    """Keep raw pixels with their capture calibration for RGB clicks and table fits."""

    @cached_property
    def depth(self):
        if self.raw is None:
            return None
        return align_depth(self.meta, self.raw, self.matrix, self.shape)


class LiveFrame(SimpleNamespace):
    @property
    def depth(self):
        return self.sensor.depth


def decode(cal, packet, stabilizer=None):
    import cv2

    m, jpeg, raw = packet
    name = m["name"]
    spec = cal.cameras[name]
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid RGB")
    h, w = bgr.shape[:2]
    K = spec.matrix.copy()
    if name != "head" and "color_k" in m and m["size"] == [w, h]:
        K = np.asarray(m["color_k"], float).reshape(3, 3)
    else:
        K[:2] *= np.array([w, h])[:, None] / np.asarray(spec.size)[:, None]
    # Head colour is raw. Wrist colour is already rectified by the camera driver.
    if name == "head" and np.any(spec.distortion):
        maps = rectification((w, h), tuple(K.ravel()), tuple(spec.distortion))
        bgr = cv2.remap(bgr, *maps, cv2.INTER_LINEAR)
        jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 87])[1]
    tr = cal.pose_cv(name, m["joints"])
    pixels = unpack_depth(m, raw) if raw else None
    sensor = SensorDepth(raw=pixels, meta=m, matrix=K, shape=(h, w))
    display = pixels
    if stabilizer is not None and pixels is not None:
        display = stabilizer.update(m, pixels, tr)
    f = LiveFrame(
        rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        sensor=sensor,
        display=display,
        moving=bool(stabilizer and stabilizer.moving),
        sdk=bool(stabilizer and stabilizer.sdk and not stabilizer.moving),
        matrix=K,
        timestamp_ns=m["t"],
        depth_ns=m.get("depth_t", m["t"]),
        joints=m["joints"],
        pose=capture_pose(cal, m["joints"]),
    )
    return View(f, tr), "data:image/jpeg;base64," + b64encode(jpeg).decode()


def capture_pose(cal, joints):
    q = {}
    for spec in cal.cameras.values():
        q.update({name: joints[ros] for ros, name in spec.ros_to_urdf})
        if spec.joint_compensation:
            name, off = spec.joint_compensation
            q[name] += off
    return tuple(q[name] for name in PROTOCOL_JOINT_NAMES)


class LiveRGBD:
    def __init__(self, host, cal, post, epoch):
        self.host, self.cal, self.post, self.epoch = host, cal, post, epoch
        self.stop = Event()
        self.lock = Lock()
        self.process = self.latest = None
        self.incoming = {}
        self.ready = Event()
        self.enhanced = True
        self.filters = {name: Stabilizer() for name in NAMES}

    def start(self):
        Thread(target=self.run, daemon=True, name="rgbd-ssh").start()

    def close(self):
        self.stop.set()
        self.ready.set()
        proc = self.process
        if proc and proc.poll() is None:
            proc.terminate()

    def publish(self, packet, error="", fps=0):
        with self.lock:
            notify = self.latest is None
            self.latest = (packet, error, fps)
        if notify and not self.stop.is_set():
            self.post("_rgb", self.epoch)

    def pop(self):
        with self.lock:
            value, self.latest = self.latest, None
        return value

    def reader(self, pipe, ended):
        try:
            while not self.stop.is_set():
                packets = receive(pipe)
                with self.lock:
                    self.incoming.update(packets)
                    self.ready.set()
        except (EOFError, OSError, ValueError, TypeError, KeyError, struct.error):
            pass
        finally:
            ended.set()
            self.ready.set()

    def session(self, proc, pool):
        ended = Event()
        self.incoming = {}
        self.ready.clear()
        Thread(target=self.reader, args=(proc.stdout, ended), daemon=True).start()
        for filt in self.filters.values():
            filt.reset()
        filtering = self.enhanced
        cache = {}
        start = monotonic()
        frames = fps = 0
        while not self.stop.is_set() and not ended.is_set():
            if not self.ready.wait(5):
                raise TimeoutError
            with self.lock:
                batch, self.incoming = self.incoming, {}
                self.ready.clear()
            now = monotonic()
            if filtering != self.enhanced:
                filtering = self.enhanced
                for filt in self.filters.values():
                    filt.reset()
            jobs = {k: pool.submit(decode, self.cal, v, self.filters[k] if filtering else None)
                    for k, v in batch.items()}
            # Join all camera jobs even if one decode fails. No native filter
            # may be destroyed while another thread is still processing it.
            if jobs:
                wait(jobs.values())
            for k, j in jobs.items():
                cache[k] = (now, *j.result())
            cache = {k: v for k, v in cache.items() if now - v[0] < 0.5}
            if not cache:
                self.publish(None, "等待相机和关节数据 / Waiting for ROS images and joints")
                continue
            frames += int("head" in batch)
            if now - start >= 1:
                fps = round(frames / (now - start), 1)
                frames, start = 0, now
            views = {k: v[1] for k, v in cache.items()}
            images = {k: v[2] for k, v in cache.items()}
            newest = max(views.values(), key=lambda v: v.frame.timestamp_ns)
            pose = newest.frame.pose
            missing = [k for k in NAMES if k not in views or views[k].frame.sensor.raw is None]
            error = "缺少深度 / Missing depth · " + ", ".join(missing) if missing else ""
            self.publish((views, images, pose), error, fps)

    def run(self):
        try:
            self._run()
        finally:
            for filt in self.filters.values():
                filt.close()

    def _run(self):
        with ThreadPoolExecutor(3, thread_name_prefix="rgbd") as pool:
            while not self.stop.is_set():
                try:
                    with subprocess.Popen(
                        command(self.host), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
                    ) as proc:
                        self.process = proc
                        try:
                            self.session(proc, pool)
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                            proc.wait(timeout=2)
                except Exception:
                    logger.exception("Camera transport failed")
                if self.stop.is_set():
                    return
                self.publish(None, "相机连接中断，正在重试 / Camera offline · Retrying")
                self.stop.wait(2)
