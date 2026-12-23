"""Isaac Lab bridge for joints, RGB-D and episode counters. No object transforms."""

import json
import logging
import os
import re
import shlex
import struct
import subprocess
import zlib
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from secrets import randbelow
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np

from ..client import PROTOCOL_JOINT_NAMES
from ..presets import Pose
from ..reach.limits import CURRENT, planning_start
from ..reach.world import SLICES
from ..sim_camera import SimulationRig
from . import ISAAC_TASKS
from .vision import NAMES, View

logger = logging.getLogger(__name__)
DT = 1 / 300
START_TOL = 0.002  # radians
SETTLE_SECONDS = 0.16  # simulated time, independent of rendering and SSH latency
HERE = Path(__file__).parent


def stack_blocks_scene(scene):
    """Shared workbench of all supported RoboDojo tasks, in base_Link.

    RoboDojo env_cfg/scene/default.yml has a 1.40 x 1.10 x 0.05 m table
    centred at (0, -0.05, 0.74). In robot/dual_tron2.yml the base is
    (0.07, -0.69, 1.245) with +90 deg yaw. Thus X_base = Y_world + 0.69,
    Y_base = 0.07 - X_world, and the surface is at Z_base = -0.48 m.
    """
    return replace(scene, edge=0.09, table_y=0.07, height=-0.48, table_size=(1.10, 1.40, 0.05))


def launch(host, root, task="stack_blocks", *, rig=None):
    if task not in ISAAC_TASKS:
        raise ValueError("Unsupported RoboDojo task")
    if not re.fullmatch(r"(?:[\w.]+@)?[\w][\w.-]*", host) or not root.startswith("/"):
        raise ValueError("Expected SSH host and absolute RoboDojo directory")
    shared = os.getenv("TRON2_ISAAC_SHARED_GPU", "")
    if shared and not re.fullmatch(r"[0-9]+", shared):
        raise ValueError("TRON2_ISAAC_SHARED_GPU must be a GPU index")
    worker = (HERE / "isaac_worker.py").read_bytes()
    profile = rig.payload() if isinstance(rig, SimulationRig) else ""
    script = (
        f"cd {shlex.quote(root)} || exit 1\nsize={len(worker)}\ntask={shlex.quote(task)}\n"
        f"shared_gpu={shared}\nvirtual_rig={shlex.quote(profile)}\n"
        + (HERE / "isaac.sh").read_text()
    )
    command = [
        "ssh",
        "-T",
        "-S",
        "none",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=3",
        host,
        "bash -c " + shlex.quote(script),
    ]
    return command, worker


def receive(pipe):
    raw = pipe.read(4)
    if len(raw) != 4:
        raise EOFError("Isaac stream closed")
    (size,) = struct.unpack("!I", raw)
    if not 0 < size <= 4096:
        raise ValueError("Bad Isaac header")
    h = json.loads(pipe.read(size))
    sizes = h["sizes"]
    if len(sizes) not in (0, 6) or any(type(n) is not int or not 0 < n <= 2_000_000 for n in sizes):
        raise ValueError("Bad RGB-D packet")
    h["pose"] = Pose.read(h["q"], h["claws"])
    if h["pose"].claws is None:
        raise ValueError("Missing gripper feedback")
    data = [pipe.read(n) for n in sizes]
    if any(len(b) != n for b, n in zip(data, sizes)):
        raise EOFError("Truncated RGB-D packet")
    return h, data


# The helper only relays bytes from the worker's private Unix socket.
# -S none is essential: multiplexing would put video back on the control TCP connection.
VIDEO_RELAY = """
import os, select, socket, sys
with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as peer:
    peer.connect(sys.argv[1])
    while True:
        ready,_,_=select.select([peer,0],[],[])
        if 0 in ready:
            ack=os.read(0,1)
            if ack!=b'+': break
            peer.sendall(ack)
        if peer in ready:
            buf=peer.recv(131072)
            if not buf: break
            sys.stdout.buffer.write(buf)
            sys.stdout.buffer.flush()
"""


def video_command(host, path):
    if not re.fullmatch(r"/tmp/tron2-[A-Za-z0-9_-]+/rgbd", path):
        raise ValueError("Invalid camera endpoint")
    return [
        "ssh",
        "-T",
        "-S",
        "none",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        host,
        shlex.join(["python3", "-u", "-c", VIDEO_RELAY, path]),
    ]


def wire_command(msg):
    """Keep every 300 Hz setpoint. The Isaac worker uses float32 targets."""
    rows = msg.get("rows")
    if rows is not None and len(rows):
        values = np.asarray(rows, dtype="<f4")
        if values.ndim != 2 or values.shape[1] not in (14, 18) or not np.isfinite(values).all():
            raise ValueError("Invalid path samples")
        msg = dict(msg)
        del msg["rows"]
        msg.update(cols=values.shape[1], packed=b64encode(zlib.compress(values.tobytes(), 1)).decode())
    return (json.dumps(msg, allow_nan=False, separators=(",", ":")) + "\n").encode()


def decode_pair(color, depth, previous=None):
    import cv2

    if color == b"=" and previous is not None:
        image, _, jpeg = previous
    elif color.startswith(b"T") and previous is not None:
        rows, cols = np.nonzero(np.unpackbits(np.frombuffer(color[1:151], np.uint8)).reshape(30, 40))
        packed = cv2.imdecode(np.frombuffer(color[151:], np.uint8), cv2.IMREAD_COLOR)
        count = (len(rows) + 15) // 16
        if packed is None or packed.shape != (16 * count, 256, 3):
            raise ValueError("Invalid RGB tiles")
        patches = packed.reshape(count, 16, 16, 16, 3).swapaxes(1, 2).reshape(-1, 16, 16, 3)
        image = previous[0][:, :, ::-1].copy()
        image.reshape(30, 16, 40, 16, 3).swapaxes(1, 2)[rows, cols] = patches[: len(rows)]
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        image = image[:, :, ::-1]
    elif color.startswith(b"J"):
        jpeg = color[1:]
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (480, 640, 3):
            raise ValueError("Expected 640x480 RGB")
        image = image[:, :, ::-1]
    else:
        raise ValueError("Missing RGB reference")
    if depth == b"=" and previous is not None:
        mm = previous[1]
    elif depth[:1] in (b"D", b"X"):
        decoder = zlib.decompressobj()
        raw = decoder.decompress(depth[1:], 640 * 480 * 2 + 1)
        if not decoder.eof or len(raw) != 640 * 480 * 2:
            raise ValueError("Invalid depth residual")
        if depth.startswith(b"D"):
            planes = np.frombuffer(raw, np.uint8).reshape(2, -1)
            mm = planes.T.copy().view("<u2").reshape(480, 640)
            np.cumsum(mm, axis=1, dtype=np.uint16, out=mm)
        elif previous is not None:
            delta = np.frombuffer(raw, "<u2").reshape(480, 640)
            mm = np.bitwise_xor(delta, previous[1])
        else:
            raise ValueError("Missing depth reference")
    else:
        raise ValueError("Bad depth encoding")
    return image, mm, jpeg


class Lens:
    """Preserve original JPEG pixel coordinates for display and click picking."""

    def __init__(self, cam):
        import cv2

        y, x = np.indices((480, 640), dtype=np.float32)
        uv = np.stack([x + 0.5, y + 0.5], axis=-1)
        xy = cv2.undistortPoints(uv.reshape(-1, 2), cam.matrix, cam.distortion).reshape(480, 640, 2)
        self.rays = np.dstack((xy, np.ones_like(x)))


class CameraView(View):
    def points(self, stride):
        import cv2

        f = self.frame
        z = f.depth[::stride, ::stride]
        ok = (z > 35) & (z <= 2000)
        optical = f.rays[::stride, ::stride] * (z.astype(np.float32)[:, :, None] * 0.001)
        xyz = cv2.transform(optical, self.transform[:3].astype(np.float32))
        return xyz[ok], f.rgb[::stride, ::stride][ok]

    def pick(self, x, y):
        if not (0 <= x < 1 and 0 <= y < 1):
            raise ValueError
        u, v = int(x * 640), int(y * 480)
        z = self.frame.depth[v, u] * 0.001
        if not 0.035 < z <= 2:
            raise ValueError
        return self.transform[:3, :3] @ (self.frame.rays[v, u] * z) + self.transform[:3, 3]


def camera_views(cal, lenses, header, payload, pool, refs):
    jobs = [pool.submit(decode_pair, *payload[k : k + 2], refs.get(NAMES[k // 2])) for k in range(0, 6, 2)]
    q = dict(zip(PROTOCOL_JOINT_NAMES, header["pose"].q, strict=True))
    views, images = {}, {}
    transforms = cal.camera_poses(q)
    for i, name in enumerate(NAMES):
        rgb, mm, jpeg = refs[name] = jobs[i].result()
        frame = SimpleNamespace(
            rgb=rgb,
            depth=mm,
            matrix=cal.cameras[name].matrix,
            rays=lenses[name].rays,
            timestamp_ns=header["stamp"],
        )
        views[name] = CameraView(frame, transforms[name])
        images[name] = "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")
    return views, images


def route_rows(station, pose):
    """Sample the reviewed time law including its endpoint. No final-pose shortcut."""
    route = station.route
    if not route or station.index or station.teach or not 0 < route.duration <= 600:
        raise ValueError
    axes = slice(14) if station.dual else SLICES[station.side]
    times = np.arange(1, int(np.ceil(route.duration / DT)) + 1) * DT
    rows = np.tile(np.r_[pose.q, pose.claws], (len(times), 1))
    rows[:, axes] = route.sample(np.minimum(times, route.duration))[0]
    return rows


def preset_rows(scene, name, limits, percent, cancel):
    """Plan both arms from measured joints, independent of the workspace IK goal."""
    from .quick_poses import SPREAD, choose_path, preset_samples
    from .timing import parameterize

    # On the 9 cm table edge, the stock spread-to-Park segment can clip the
    # desk. Try a rearward shoulder pitch, validated like any other waypoint.
    via = np.array(SPREAD)
    via[[0, 7]] = np.deg2rad(10)
    path, _ = choose_path(scene, name, cancel, limits=limits, via=via)
    route = parameterize(path)[0].scaled(percent)
    _, rows = preset_samples(route)
    return rows[1:], "MoveJ" if len(path) == 2 else "ServoJ", route.duration


def split_axes(packet):
    """Keep numeric pose axes for IK and preserve each jaw's command atomically."""
    if not isinstance(packet, dict) or not packet:
        raise ValueError("Expected auxiliary axes")
    axes, settings = {}, {}
    for key, value in packet.items():
        if key in ("2", "3"):
            if isinstance(value, dict):
                if set(value) != {"opening", "speed", "force"}:
                    raise ValueError("Incomplete gripper command")
                speed, force = value["speed"], value["force"]
                if any(type(v) is not int or not 0 <= v <= 100 for v in (speed, force)):
                    raise ValueError("Invalid gripper setting")
                value = value["opening"]
            else:
                speed = force = 50
            settings[key] = (speed, force)
        axes[key] = value
    return axes, settings


class Isaac:
    def __init__(self, args, cal, post):
        self.host, self.root = args.isaac_host, args.isaac_root
        self.task = getattr(args, "isaac_task", "stack_blocks")
        self.command, self.source = launch(self.host, self.root, self.task, rig=cal)
        self.layout = self.layouts = 0
        self.stream = self.episode = 0
        self.transition = "start"
        self.gpu_unavailable = False
        self.request = Event()
        self.request.set()
        self.cal, self.post = cal, post
        self.process = self.video = None
        self.state_stamp = 0
        self.stop = Event()
        self.lock = Lock()
        self.pending = {}
        self.pose = None
        self.settle_anchor = None
        self.arm_running = False
        self.claw_targets = self.motion_error = None
        self.controller = self.arm_mode = self.arm_receipt = None
        self.serial = 0
        self.quick = {}
        self.grip = {}
        self.home = None
        self.preset = None
        self.preset_issue = None
        self.planning = None
        self.plan_cancel = Event()
        self.busy = False
        self.status = "starting"
        self.last = 0
        self.worker = Thread(target=self.read, daemon=True, name="isaac")
        self.stats = {"fps": 0, "hz": 0, "rtf": 0}
        self.tx = ThreadPoolExecutor(1, thread_name_prefix="sim-command")

    def notify(self, key, value):
        with self.lock:
            wake = key not in self.pending
            self.pending[key] = value
        if wake:
            self.post(key)

    def pop(self, key):
        with self.lock:
            return self.pending.pop(key)

    def read(self):
        # One reader owns the entire lifetime of each SSH process. Wait for its
        # exit (and the remote GPU lock release) before starting a different task.
        while self.request.wait():
            self.request.clear()
            if self.stop.is_set():
                return
            stream = self.stream
            try:
                self.read_task(stream)
            except Exception:
                if not self.stop.is_set() and stream == self.stream:
                    if not self.gpu_unavailable:
                        logger.exception("Isaac session ended")
                    self.post("_lost", stream)

    def read_video(self, stream, path, ended):
        import cv2

        command = video_command(self.host, path)
        lenses = {k: Lens(self.cal.cameras[k]) for k in NAMES}
        with ThreadPoolExecutor(3) as pool:
            while not ended.is_set() and self.stream == stream and not self.stop.is_set():
                p = None
                try:
                    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    self.video = p
                    refs = {}
                    episode = None
                    while not ended.is_set() and stream == self.stream and not self.stop.is_set():
                        h, data = receive(p.stdout)
                        if self.stream != stream or ended.is_set():
                            return
                        if h["episode"] != episode:
                            refs.clear()
                            episode = h["episode"]
                        h["stream"] = stream
                        if self.current_frame(h):
                            views, images = camera_views(self.cal, lenses, h, data, pool, refs)
                            self.frame_count += 1
                            self.frame_bytes += sum(map(len, data))
                            self.frame_lag = max(0, round((self.state_stamp - h["stamp"]) / 1e6))
                            self.notify("_camera", (h, views, images))
                        # Permit the next capture only once this one is decoded.
                        p.stdin.write(b"+")
                        p.stdin.flush()
                except (OSError, EOFError, ValueError, zlib.error, cv2.error):
                    if self.stream == stream and not self.stop.is_set() and not ended.is_set():
                        logger.warning("Isaac video interrupted; requesting a fresh key frame", exc_info=True)
                finally:
                    if p:
                        self.close_input(p)
                        p.stdout.close()
                        if p.poll() is None:
                            p.terminate()
                        try:
                            p.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                        if self.video is p:
                            self.video = None
                ended.wait(0.5)

    def read_task(self, stream):
        ended = Event()
        reader = None
        try:
            if self.stop.is_set():
                return
            self.process = p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            if self.stop.is_set():
                p.terminate()
                return
            p.stdin.write(self.source)
            p.stdin.flush()
            self.frame_count = self.frame_bytes = self.frame_lag = 0
            start = None
            states = 0

            while not self.stop.is_set() and stream == self.stream:
                h, data = receive(p.stdout)
                if data:
                    raise ValueError("Unexpected video in control stream")
                if self.stop.is_set() or stream != self.stream:
                    break
                if reader is None:
                    reader = Thread(
                        target=self.read_video,
                        args=(stream, h["video"], ended),
                        name="isaac-video",
                        daemon=True,
                    )
                    reader.start()
                if h["episode"] != self.episode:
                    start = None
                    states = 0
                    continue
                self.state_stamp = h["stamp"]
                h["stream"] = stream
                self.notify("_joints", h)
                now = monotonic()
                states += 1
                if start is None or now - start[0] >= 2:
                    if start:
                        span = now - start[0]
                        self.stats = {
                            "fps": round((self.frame_count - start[3]) / span, 1),
                            "hz": round(states / span, 1),
                            "rtf": round((h["step"] - start[1]) * DT / (h["elapsed"] - start[2]), 2),
                            "videoLagMs": self.frame_lag,
                            "videoKBs": round((self.frame_bytes - start[4]) / span / 1000),
                        }
                    states = 0
                    start = now, h["step"], h["elapsed"], self.frame_count, self.frame_bytes
        finally:
            ended.set()
            video = self.video
            if video and video.poll() is None:
                video.terminate()
            if reader:
                reader.join(timeout=3)
            p = self.process
            if p:
                p.stdout.close()
                self.close_input(p)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait()
                if stream == self.stream and reader is None and p.returncode == 75:
                    self.gpu_unavailable = True
                self.process = None

    def transmit(self, msg):
        stream = self.stream
        p = self.process
        if not p:
            return
        try:
            p.stdin.write(wire_command(msg))
            p.stdin.flush()
        except (OSError, ValueError):
            self.post("_lost", stream)

    def feedback(self):
        if self.pose is None:
            return None
        # Angles are measured in degrees. Gripper values are measured percentages.
        return [*np.rad2deg(self.pose.q[14:]).tolist(), *self.pose.claws]

    @staticmethod
    def ranges(station):
        # UI and worker share the active profile intersected with the head joint limits.
        limits = station.limits
        lo = np.maximum(limits.lower[14:], CURRENT.lower[14:])
        hi = np.minimum(limits.upper[14:], CURRENT.upper[14:])
        return [np.rad2deg(lo).tolist() + [0, 0], np.rad2deg(hi).tolist() + [100, 100]]

    def can_adjust(self, station):
        return bool(
            self.status == "live"
            and self.pose
            and (not self.busy or self.quick or self.arm_running)
            and not (station.vision.inspect or station.program.preview or station.editors or station.dragging)
        )

    def adjust(self, station, changes):
        """Only named camera or gripper channels may be changed, even from a Teach preview."""
        if not self.can_adjust(station) or not isinstance(changes, dict) or not changes:
            raise ValueError
        lo, hi = self.ranges(station)
        changes, settings = split_axes(changes)
        updated = self.quick.copy()
        for key, value in changes.items():
            if (
                key not in ("0", "1", "2", "3")
                or type(value) not in (int, float)
                or not -float("inf") < value < float("inf")
            ):
                raise ValueError
            i = int(key)
            if lo[i] > hi[i]:
                raise ValueError
            updated[key] = float(np.clip(value, lo[i], hi[i]))
        if not self.quick and not self.arm_running:
            station.invalidate(defer=True)
        self.preset_issue = None
        self.grip = {**(self.grip if self.quick else {}), **settings}
        self.quick = updated
        self.busy = True
        self.serial += 1
        # Send the complete pending set so replacing a queued packet cannot lose an axis.
        self.tx.submit(self.transmit, {"id": self.serial, "quick": updated, "grip": self.grip})

    def submit_pose(self, side, route):
        self.arm_running = self.busy = True
        self.motion_error = self.arm_receipt = None
        self.serial += 1
        self.tx.submit(self.transmit, dict(id=self.serial, method=route.mode, side=side,
                                           tcp=route.tcp, duration=route.duration))

    def submit(self, rows, method="ServoJ", duration=None, aux=None):
        self.arm_running = bool(len(rows))
        self.motion_error = self.arm_receipt = None
        msg = {"rows": []}
        if self.arm_running:
            samples = np.asarray(rows)
            if method == "MoveJ":
                samples = samples[-1:]
            msg.update(rows=samples[:, :14].tolist(), method=method, duration=duration)
            if aux:
                msg["aux"] = aux
        self.serial += 1
        self.busy = True
        self.tx.submit(self.transmit, {"id": self.serial, **msg})

    def start_preset(self, station, name):
        if not self.can_adjust(station) or self.busy:
            return
        self.preset_issue = None
        scene = replace(station.scene, start=self.pose.q, openings=self.pose.claws)
        self.plan_cancel = Event()
        self.preset = name
        self.busy = True
        self.planning = station.pool.submit(
            preset_rows, scene, name, station.limits, station.percent, self.plan_cancel
        )
        self.planning.add_done_callback(lambda future: self.post("_preset", future))

    def cancel_planning(self):
        self.plan_cancel.set()
        self.planning = self.preset = None
        self.busy = False

    def planned(self, station, future):
        if self.planning is not future:
            return
        self.planning = None
        try:
            rows, method, duration = future.result()
        except ValueError as exc:
            self.preset_issue = {
                "Already at pose": "already",
                "Outside profile": "limits",
            }.get(str(exc), "blocked")
            logger.info("Isaac preset %s: %s", self.preset, exc)
        except Exception:
            logger.exception("Isaac preset planning failed")
            self.preset_issue = "failed"
        else:
            if self.status == "live":
                station.invalidate(defer=True)
                self.submit(rows, method, duration)
                return
            self.preset_issue = "stale"
        self.cancel_planning()
        if self.preset_issue == "already":
            self.sync(station)

    @staticmethod
    def close_input(process):
        try:
            process.stdin.close()
        except OSError:
            pass

    def close(self):
        self.plan_cancel.set()
        self.stop.set()
        self.request.set()
        self.tx.shutdown(wait=False, cancel_futures=True)
        p = self.process
        if p:
            self.close_input(p)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.terminate()
        if self.worker.is_alive():
            self.worker.join(timeout=1)

    def alignment(self, station):
        if self.pose is None:
            return "waiting"
        try:
            start = planning_start(self.pose.q, station.limits)
        except ValueError:
            return "limits"
        if np.max(np.abs(np.subtract(start, station.scene.start))) < START_TOL and np.allclose(
            self.pose.claws, station.scene.openings, atol=0.5
        ):
            return "aligned"
        return "changed"

    def aligned(self, station):
        return self.alignment(station) == "aligned"

    def follow_start(self, station, frame, now, alignment):
        """Rebase a live workspace once residual contact motion has settled."""
        if (
            alignment != "changed"
            or station.source != "isaac"
            or station.teach
            or self.busy
            or frame["moving"]
            or station.dragging
            or station.editors
            or station.vision.inspect
            or station.program.preview
        ):
            self.settle_anchor = None
            return False

        stamp = frame["step"] * DT if "step" in frame else now
        # Compare against a fixed anchor, not consecutive frames. Slow load
        # deflection can be tiny per sample but invalidate a path in 200 ms.
        if self.settle_anchor is not None:
            since, anchor = self.settle_anchor
            if (
                stamp >= since
                and np.allclose(anchor.claws, self.pose.claws, atol=0.5)
                and np.max(np.abs(np.subtract(anchor.q, self.pose.q))) < START_TOL / 2
            ):
                if stamp - since < SETTLE_SECONDS:
                    return False
                replan = (
                    station.route is not None or station.status == "planning" or station.auto_due is not None
                )
                if self.sync(station) and replan and not station.auto:
                    # Refresh a requested path once, without turning Auto plan on.
                    station.auto_due = now
                return True
        self.settle_anchor = (stamp, self.pose)
        return False

    def sync(self, station):
        self.settle_anchor = None
        if self.pose is None:
            return False
        try:
            q = planning_start(self.pose.q, station.limits)
        except ValueError:
            if not station.teach:
                # Cancel any pending result for the previous pose, including after Run path.
                station.invalidate(defer=True)
                station.status = "invalid_start"
            return False
        if self.quick and not self.arm_running and station.teach and station.before:
            # Retain unsent arm edits in Teach. Workspace gets the actual simulator state.
            _, _, side, limits, *_ = station.before
            base = replace(station.scene, start=q, openings=self.pose.claws)
            station.before = (base, "isaac", side, limits, None, 0, None)
            draft = [*station.scene.start, *station.scene.openings]
            for k in self.quick:
                idx = 14 + int(k)
                draft[idx] = (*q, *self.pose.claws)[idx]
            station.load(draft[:16], draft[16:], "edited")
            return True
        else:
            station.load(q, self.pose.claws, "isaac")
            if station.teach and station.before:
                # Leaving Teach must not restore a path from before this simulator move.
                _, _, side, limits, *_ = station.before
                station.before = (station.scene, "isaac", side, limits, None, 0, None)
            return True

    def state(self, station):
        ready = self.status == "live" and not self.busy
        alignment = self.alignment(station)
        aligned = alignment == "aligned"
        active = not (
            station.vision.inspect or station.program.preview or station.editors or station.dragging
        )
        path = bool(station.route and station.status == "ok" and not station.index and aligned)
        return dict(
            status=self.status,
            task=self.task,
            canChangeTask=self.can_change_task(station),
            layout=self.layout,
            layouts=self.layouts,
            transition=self.transition,
            gpuUnavailable=self.gpu_unavailable,
            busy=self.busy,
            preset=self.preset,
            planning=self.planning is not None,
            presetIssue=self.preset_issue,
            aligned=aligned,
            outsideLimits=alignment == "limits",
            quick=self.quick,
            armRunning=self.arm_running,
            clawTargets=self.claw_targets,
            motionError=self.motion_error,
            controller=self.controller,
            armMode=self.arm_mode,
            armReceipt=self.arm_receipt,
            feedback=self.feedback(),
            home=self.home,
            ranges=self.ranges(station),
            canAdjust=self.can_adjust(station),
            available=bool(ready and active and (not aligned if station.teach else path)),
            **self.stats,
        )

    def can_change_task(self, station):
        return (
            not self.busy and self.status in ("live", "lost") and not station.dragging and not station.editors
        )

    def change_scene(self, station, action):
        """Rebuild only for a task change or a disconnected session."""
        if not self.can_change_task(station):
            return
        restart = action in ISAAC_TASKS or action == "retry"
        if restart:
            task = self.task if action == "retry" else action
            if task == self.task and self.status != "lost":
                return
            command, source = launch(self.host, self.root, task, rig=self.cal)
        elif self.status != "live" or not self.layouts:
            return
        elif action == "reset":
            index = self.layout
        elif action in ("previous", "next", "random") and self.layouts > 1:
            delta = {"previous": -1, "next": 1}.get(action)
            if delta is None:
                delta = 1 + randbelow(self.layouts - 1)
            index = (self.layout + delta) % self.layouts
        else:
            return

        station.invalidate(defer=True)
        station.vision.close()
        station.vision.status = "loading"
        self.quick = {}
        self.grip = {}
        self.claw_targets = self.motion_error = None
        self.controller = self.arm_mode = self.arm_receipt = None
        self.arm_running = False
        self.preset_issue = self.pose = self.home = None
        self.stats = {"fps": 0, "hz": 0, "rtf": 0}
        self.serial += 1
        self.transition = "switch" if restart else action
        self.busy = True
        self.status = "starting"
        if restart:
            self.stream += 1
            self.gpu_unavailable = False
            self.episode = self.layout = self.layouts = 0
            self.task, self.command, self.source = task, command, source
            previous = self.process
            if previous:
                # Bind to the original pipe, even if it closes just before the job runs.
                self.tx.submit(self.close_input, previous)
            self.request.set()
        else:
            self.episode = self.serial
            self.tx.submit(self.transmit, {"id": self.serial, "layout": index})

    def current_frame(self, h):
        return h.get("stream", 0) == self.stream and h.get("episode", 0) == self.episode

    def action(self, station, value):
        action, revision = value
        if action in ISAAC_TASKS or action in ("retry", "reset", "previous", "next", "random"):
            if revision == station.revision:
                self.change_scene(station, action)
            return
        if self.status != "live":
            raise ValueError
        if self.busy:
            if action == "stop" and (self.arm_running or not self.quick):
                if self.planning is not None:
                    self.cancel_planning()
                else:
                    self.submit([])
            return
        if action in ("prepare", "park"):
            if revision == station.revision:
                self.start_preset(station, action)
            return
        self.preset_issue = None
        if action == "sync":
            if not self.sync(station) and station.teach:
                raise ValueError
            return
        if action != "run" or revision != station.revision or not self.state(station)["available"]:
            raise ValueError
        if station.teach:
            # Send edited auxiliary axes separately so later manual inputs win.
            a = np.r_[self.pose.q, self.pose.claws]
            b = np.r_[station.scene.start, station.scene.openings]
            delta = abs(a - b)
            duration = max(0.4, np.max(delta[:16]) * 1.5, np.max(delta[16:]) * 0.008)
            goals = [*np.rad2deg(b[14:16]), *b[16:]]
            self.submit([b], "MoveJ", float(duration), {
                str(i): float(x) for i, x in enumerate(goals) if delta[14 + i] > 1e-6
            })
        elif getattr(station.route, "mode", None) in ("MoveP", "MoveL"):
            self.submit_pose(station.side, station.route)
        else:
            method = "MoveJ" if len(station.route.vertices) == 2 else "ServoJ"
            self.submit(route_rows(station, self.pose), method, station.route.duration)
        station.playing = False

    def consume(self, station, events, now):
        from .scene import render

        other = []
        refresh = False
        vision = station.vision
        for key, value, uid in events:
            if key == "_preset":
                self.planned(station, value)
                refresh = True
            elif key == "_lost":
                if value is not None and value != self.stream:
                    continue
                self.transition = None
                if self.quick or self.preset:
                    station.status = "failed"
                self.quick = {}
                self.grip = {}
                self.arm_running = False
                self.status = "lost"
                self.cancel_planning()
                vision.close()
                vision.status = "error"
                refresh = True
            elif key == "_joints":
                h = self.pop(key)
                if self.status == "lost" or not self.current_frame(h):
                    continue
                refresh |= self.status != "live"
                first = self.pose is None
                prior = self.pose
                watch = not first and not self.busy and not station.teach
                previous = self.alignment(station) if watch else None
                self.pose = h["pose"]
                self.claw_targets = h.get("clawTargets")
                self.controller = h.get("controller")
                self.arm_mode = h.get("armMode")
                if h["command"] == self.serial:
                    self.motion_error = h.get("motionError")
                    self.arm_receipt = h.get("armReceipt")
                alignment = self.alignment(station) if watch else None
                if watch and previous != alignment:
                    refresh = True
                self.status = "live"
                self.last = now
                done = self.busy and self.planning is None and h["command"] == self.serial and not h["moving"]
                if first:
                    self.transition = None
                    self.layout = h.get("layout", 0)
                    self.layouts = h.get("layouts", 1)
                    self.home = self.feedback()[:2]
                if first or done:
                    self.busy = False
                    synced = self.sync(station)
                    self.arm_running = False
                    if (self.quick or self.preset) and not synced:
                        station.status = "invalid_start"
                        if self.preset:
                            self.preset_issue = "limits"
                    self.preset = None
                    self.quick = {}
                    self.grip = {}
                    refresh = True
                elif self.follow_start(station, h, now, alignment):
                    refresh = True
                elif (
                    station.peers
                    and not vision.inspect
                    and (
                        prior.claws != self.pose.claws
                        or np.max(np.abs(np.subtract(prior.q, self.pose.q))) > 1e-6
                    )
                ):
                    with station.server.atomic():
                        render(station.view.robot, self.pose.q, self.pose.claws)
            elif key == "_camera":
                packet = self.pop(key)
                if self.status == "lost" or not self.current_frame(packet[0]):
                    continue
                starting = vision.status == "loading"
                with station.server.atomic():
                    vision.simulation_frame(*packet)
                refresh |= starting
            else:
                other.append((key, value, uid))
        if self.status == "live" and now - self.last > 3:
            self.status = "stale"
            if self.planning is not None:
                self.cancel_planning()
                self.preset_issue = "stale"
            refresh = True
        return other, refresh
