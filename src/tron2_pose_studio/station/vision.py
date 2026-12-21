"""Three calibrated Cap-X RGB-D views. Camera poses belong to capture time."""

import logging
from base64 import b64encode
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..client import PROTOCOL_JOINT_NAMES
from ..reach.limits import CURRENT
from ..reach.world import quat
from .cloud import Layer, layers
from .fusion import Surface, combine, native_layers

NAMES = ("head", "left_wrist", "right_wrist")
logger = logging.getLogger(__name__)
# Limit 3D traffic independently of the incoming RGB-D streams.
CLOUD_HZ = {9: 15, 5: 15, 3: 10, 2: 7, 1: 3}


def build_cloud(views, stride):
    result = {}
    for name, view, mask in views:
        sample = view.points(stride)
        if sample is None:
            continue
        points, colors = sample
        if mask is not None:
            valid = mask.keep(points)
            points, colors = points[valid], colors[valid]
        if len(points):
            result[name] = (points, colors)
    return result


def is_live_frame(frame):
    from .rgbd import LiveFrame

    return isinstance(frame, LiveFrame)


def has_depth(f):
    return f.sensor.raw is not None if is_live_frame(f) else f.depth is not None


def enhanced_cloud(views, stride, goals, table, previous, pool):
    def process(item):
        name, view, mask, tips = item
        f = view.frame
        targets = np.asarray([*goals, *tips], np.float32)
        if is_live_frame(f):
            rays = pixel_rays(f.display.shape, tuple(f.sensor.meta["k"]), 1)
            return name, native_layers(name, view, mask, stride, targets, table, rays)
        rays = pixel_rays(f.depth.shape, tuple(f.matrix.ravel()), 1)
        return name, layers(name, view, mask, stride, targets, table, previous.get(name), rays)

    result, history, surfaces = {}, {}, {}
    for name, (parts, h) in pool.map(process, [v for v in views if has_depth(v[1].frame)]):
        result.update(parts)
        if isinstance(h, Surface):
            surfaces[name] = h
        else:
            history[name] = h
    return combine(result, surfaces, pool), history


def project(frame, transform, u, v, depth):
    pixel = np.stack(np.broadcast_arrays(u, v, np.ones_like(u)), axis=-1)
    optical = (pixel @ np.linalg.inv(frame.matrix).T) * np.asarray(depth)[..., None]
    return optical @ transform[:3, :3].T + transform[:3, 3]


@lru_cache(maxsize=9)
def pixel_rays(shape, matrix, stride):
    """Cache the optical ray per sampled pixel, independent of camera pose."""
    v, u = np.indices(shape, dtype=np.float32)
    pixel = np.stack((u * stride, v * stride, np.ones_like(u)), axis=-1)
    inv = np.linalg.inv(np.asarray(matrix).reshape(3, 3))
    return np.einsum("ij,hwj->hwi", inv.astype(np.float32), pixel)


@dataclass
class View:
    frame: object
    transform: np.ndarray

    def points(self, stride):
        f = self.frame
        if f.depth is None:
            return None
        z = f.depth[::stride, ::stride]
        ok = np.isfinite(z) & (z > 0.035) & (z <= 2.0)
        rays = pixel_rays(z.shape, tuple(f.matrix.ravel()), stride)
        optical = rays * z.astype(np.float32, copy=False)[..., None]
        xyz = np.einsum("ij,hwj->hwi", self.transform[:3, :3].astype(np.float32), optical)
        xyz += self.transform[:3, 3].astype(np.float32)
        return xyz[ok], f.rgb[::stride, ::stride][ok]

    def pick(self, x, y):
        if not (0 <= x < 1 and 0 <= y < 1) or self.frame.depth is None:
            raise ValueError
        depth = self.frame.depth
        h, w = depth.shape
        u, v = int(x * w), int(y * h)
        z = depth[v, u]
        if not 0.035 < z <= 2.0:
            raise ValueError
        return project(self.frame, self.transform, u, v, z)

    def image(self):
        import cv2

        ok, data = cv2.imencode(".jpg", self.frame.rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 87])
        if not ok:
            raise ValueError
        return "data:image/jpeg;base64," + b64encode(data).decode()


def decode(cal, frames):
    return {k: View(frames[k], cal.pose_cv(k, frames[k].joints)) for k in NAMES}


def cloud_hit(camera, x, y, clouds, stride):
    """Return a visible depth sample, never a table intersection or an average."""
    scale = 2 * np.tan(camera.fov / 2)
    ray = np.array([(x - 0.5) * camera.aspect * scale, (y - 0.5) * scale, 1.0])
    ray = Rotation.from_quat(camera.wxyz, scalar_first=True).apply(ray / np.linalg.norm(ray))
    best, nearest = None, np.inf
    for name, data in clouds.items():
        if isinstance(data, Layer):
            points, measured, size = data.points, data.measured, data.size
        else:
            points = measured = data
            size = point_size(name, stride)
        delta = points - np.asarray(camera.position, dtype=np.float32)
        along = np.einsum("ij,j->i", delta, ray)
        radial = delta - along[:, None] * ray
        distance2 = np.einsum("ij,ij->i", radial, radial)
        # Allow a small screen-space tolerance for gaps between adjacent depth pixels.
        radius = np.maximum(size / 2, 2.5 * scale * along / camera.image_height)
        hits = np.flatnonzero((along > 0) & (along < nearest) & (distance2 <= radius**2) & np.isfinite(measured[:, 0]))
        if len(hits):
            i = hits[along[hits].argmin()]
            best, nearest = measured[i], along[i]
    if best is None or not np.isfinite(best).all():
        raise ValueError("No visible depth")
    return best.astype(float)


def point_size(name, stride):
    return (0.002 if name == "head" else 0.0013) * stride


class Vision:
    def __init__(self, args, cal, api, post):
        self.cal = cal
        self.volume = self.section_packet = None
        self.section_pose = (.4, .1, -.42, 1., 0.)
        self.volume_available = False
        self.mask = self.stream = None
        self.openings = (100, 100)
        self.host = getattr(args, "camera_host", None)
        self.fps = 0
        self.error = ""
        self.isaac = bool(getattr(args, "isaac_host", None))
        self.clouds = {}
        self.path = args.rgbd_snapshot
        self.profile = args.rgbd_profile
        self.api = api
        self.post = post
        self.epoch = 0
        self.serial = 0
        self.cloud_id = 0
        self.depth_frames = deque(maxlen=12)
        self.cloud_frames = deque(maxlen=3)
        self.stop = Event()
        self.views = {}
        self.enabled = list(NAMES)
        self.options = {"selfPoints": True, "axes": False, "cloud": True, "frusta": True}
        if self.isaac:
            self.options["frusta"] = False
        self.stride = 2
        self.enhanced = True
        self.real_cloud = False
        self.targets = []
        self.table = None
        self._history = {}
        self._cameras = None
        self._updates = deque(maxlen=60)
        self._worker = None
        self._job = None
        self._submitted = None
        self._next_cloud = 0
        self.handles = []
        self.point = None
        self.packet = None
        self.pose = None
        self.inspect = False
        self.status = "off"
        self.thread = None

    def close(self):
        self.volume = self.section_packet = None
        self.epoch += 1
        self.real_cloud = False
        self.depth_frames.clear()
        self.cloud_frames.clear()
        self._history = {}
        self._updates.clear()
        self.stop.set()
        if self.stream:
            self.stream.close()
            self.stream = None
        self.error = ""
        self.openings = (100, 100)
        self.fps = 0
        self.status = "off"
        self.packet = self.point = self.pose = None
        self.inspect = False
        self.views = {}
        self.draw()
        if self._worker is not None:
            self._worker.shutdown(wait=False, cancel_futures=True)
            self._worker = None

        if self._cameras is not None:
            self._cameras.shutdown(wait=False, cancel_futures=True)
            self._cameras = None

    def start_live(self):
        from .rgbd import LiveRGBD

        self.close()
        self.status = "loading"
        self.real_cloud = True
        self.stream = LiveRGBD(self.host, self.cal, self.post, self.epoch)
        self.stream.enhanced = self.enhanced
        self.stream.start()

    def accept_live(self, epoch):
        if epoch != self.epoch or not self.stream:
            return
        packet, self.error, self.fps = self.stream.pop()
        if not packet:
            self.views = {}
            self.volume = self.section_packet = None
            self.depth_frames.clear()
            self.packet = self.pose = self.point = None
            self.status = "loading"
            self.draw()
            return
        self.views, images, self.pose = packet
        self.serial += 1
        self.remember(images)
        self.status = "live"
        self.point = None
        self.draw(streaming=True)

    def start(self):
        if not (self.path or self.profile) or self.thread and self.thread.is_alive():
            raise ValueError
        self.close()
        self.status = "loading"
        self.inspect = True
        self.stop = Event()
        self.thread = Thread(target=self.read, args=(self.epoch, self.stop), daemon=True)
        self.thread.start()

    def read(self, epoch, stop):
        stream = None
        try:
            if self.path:
                from capx.tron2_observe.snapshot import load_snapshot
            else:
                from capx.tron2_observe.live import LiveCaptureStream

                stream = LiveCaptureStream(self.cal, self.profile, timeout_s=6, max_camera_skew_ms=100)
            while not stop.is_set():
                frames = load_snapshot(self.cal, self.path) if self.path else stream.capture()
                views = decode(self.cal, frames)
                images = {k: v.image() for k, v in views.items()}
                ack = Event()
                self.post("images", (epoch, views, images, ack))
                if not stream:
                    break
                while not stop.is_set() and not ack.wait(0.1):
                    pass
        except Exception:
            logger.exception("RGB-D input failed")
            self.post("images", (epoch, None, None, Event()))
        finally:
            if stream:
                stream.close()

    def accept(self, epoch, views, images, ack):
        ack.set()
        if epoch != self.epoch:
            return
        if not views:
            self.close()
            self.status = "error"
            return
        self.views = views
        self.serial += 1
        self.point = None
        self.remember(images)
        self.status = "record" if self.path else "live"
        q = {}
        for k, spec in self.cal.cameras.items():
            q.update({name: views[k].frame.joints[ros] for ros, name in spec.ros_to_urdf})
            if spec.joint_compensation:
                joint, off = spec.joint_compensation
                q[joint] += off
        self.pose = tuple(q[name] for name in PROTOCOL_JOINT_NAMES)
        self.draw(streaming=not self.path)

    def remember(self, images):
        from .camera_edit import camera_packet
        if self.volume_available and (self.real_cloud or self.isaac) and self.volume is None:
            from .depth_volume import Volume
            self.volume = Volume()
        optics = {
            k: camera_packet(v, self.cal.cameras[k], metadata_only=self.volume is not None)
            for k, v in self.views.items() if self.cal and k in self.cal.cameras
        }
        self.packet = {"images": images, "serial": self.serial, "optics": optics}
        # Keep only the depth and calibration for recently displayed RGB frames.
        views = {}
        for name, view in self.views.items():
            frame = view.frame.sensor if is_live_frame(view.frame) else SimpleNamespace(
                depth=view.frame.depth, matrix=view.frame.matrix, rays=getattr(view.frame, "rays", None),
                shape=view.frame.rgb.shape[:2] if view.frame.depth is None and name in optics else None,
            )
            views[name] = type(view)(frame, view.transform)
        self.depth_frames.append((self.serial, views))

    def surface(self, camera, source, serial, x, y):
        if not (0 <= x < 1 and 0 <= y < 1) or type(serial) is not int:
            raise ValueError
        if source == "cloud" and self.options["cloud"]:
            for index, clouds, stride in reversed(self.cloud_frames):
                if index == serial:
                    return cloud_hit(camera, x, y, clouds, stride)
        elif source in NAMES:
            for index, views in reversed(self.depth_frames):
                if serial == index and source in views:
                    return views[source].pick(x, y)
        raise ValueError("Frame unavailable")

    def action(self, command, value):
        if command == "start":
            self.start()
        elif command == "close":
            self.close()
        elif command == "freeze" and self.status == "live":
            self.epoch += 1
            self.stop.set()
            if self.stream:
                self.stream.close()
                self.stream = None
            self.status = "paused"
            self.draw()
        elif command == "inspect":
            self.inspect = not self.inspect
        elif command == "pick":
            serial, name, x, y = value
            if serial != self.serial or self.status not in ("record", "paused"):
                raise ValueError
            self.point = None
            try:
                if name not in self.views:
                    raise ValueError
                self.point = self.views[name].pick(x, y)
            finally:
                self.draw()
        elif command == "eye" and value in NAMES:
            self.volume = self.section_packet = None
            if self.volume_available and (self.isaac or self.real_cloud):
                from .depth_volume import Volume
                self.volume = Volume()
            self.enabled.remove(value) if value in self.enabled else self.enabled.append(value)
            self.draw()
        elif command == "enhanced" and type(value) is bool:
            self.enhanced = value
            if self.stream and self.real_cloud:
                self.stream.enhanced = value
            self._history = {}
            self.cloud_frames.clear()
            self.draw()
        elif command in self.options:
            self.options[command] = not self.options[command]
            self.draw()
        elif command == "stride" and type(value) is int and value in CLOUD_HZ:
            self.stride = value
            self.draw()
        else:
            raise ValueError

    def simulation_frame(self, h, views, images):
        if self.status not in ("loading", "live"):
            return
        self.views = views
        self.pose = h["pose"].q
        self.openings = h["pose"].claws
        self.serial += 1
        self.remember(images)
        self.status = "live"
        self.draw(streaming=True)

    def draw(self, streaming=False):
        clean = self.real_cloud and self.enhanced
        if not streaming:
            self._updates.clear()
            # Discard late results after switching sources, freezing or changing settings.
            if self._job is not None:
                self._job.cancel()
                self._job = None
            self._next_cloud = 0
        elif self._job is not None or monotonic() < self._next_cloud:
            return
        for handle in self.handles:
            handle.remove()
        self.handles = []
        snapshots = []
        for i, k in enumerate(NAMES):
            if k not in self.enabled or k not in self.views:
                continue
            v = self.views[k]
            r = v.transform
            name = "/rgbd/" + k
            pose = {"wxyz": quat(r[:3, :3]), "position": r[:3, 3]}
            if self.options["axes"]:
                self.handles.append(
                    self.api.add_frame(name + "/optical", axes_length=0.08, axes_radius=0.002, **pose)
                )
            if self.options["frusta"]:
                h, w = v.frame.rgb.shape[:2]
                fov = 2 * np.arctan(h / (2 * v.frame.matrix[1, 1]))
                self.handles.append(
                    self.api.add_camera_frustum(
                        name + "/frustum",
                        fov=fov,
                        aspect=w / h,
                        scale=0.075,
                        thickness=1.7,
                        thickness_units="screen",
                        color=((245, 191, 72), (75, 205, 255), (218, 141, 255))[i],
                        **pose,
                    )
                )
            if self.volume is not None:
                if has_depth(v.frame):
                    mask = self.mask
                    if mask is not None and self.pose is not None:
                        mask.update(getattr(v.frame, "pose", self.pose), self.openings)
                        mask = copy(mask)
                    snapshots.append((k, v, mask, self.cal.cameras[k]))
            elif self.options["cloud"]:
                mask = None
                tips = ()
                if self.mask and self.pose is not None and (clean or not self.options["selfPoints"]):
                    # update() replaces transforms. The worker reads only this captured list.
                    self.mask.update(getattr(v.frame, "pose", self.pose), self.openings)
                    tips = self.mask.tips if clean else ()
                    if not self.options["selfPoints"]:
                        mask = copy(self.mask)
                snapshots.append((k, v, mask, tips) if clean else (k, v, mask))
        if self.point is not None:
            self.handles.append(
                self.api.add_icosphere("/rgbd/pick", position=self.point, radius=0.009, color=(255, 87, 74))
            )

        if self.volume is not None and snapshots:
            # Decouple the high-density depth feed from the 3D display toggle.
            # Never queue stale frames. finish_cloud schedules the latest one.
            if self._worker is None:
                self._worker = ThreadPoolExecutor(1, thread_name_prefix="rgbd-cloud")
            if self._cameras is None:
                self._cameras = ThreadPoolExecutor(3, thread_name_prefix="rgbd-filter")
            self._submitted = self.serial
            self._job = self._worker.submit(
                self.volume.update, snapshots, self.section_pose,
                self.stride if self.options["cloud"] else 0, self.options["selfPoints"],
                self._cameras, self.serial,
            )
            self._job.add_done_callback(lambda done: self.post("_cloud", done))
            return
        if self.volume is not None:
            self.section_packet = None
        if snapshots and (self.status == "live" or clean):
            # Only one frame in flight. New video never waits on point projection.
            if self._worker is None:
                self._worker = ThreadPoolExecutor(1, thread_name_prefix="rgbd-cloud")
            hz = (10 if self.stride == 1 else 30) if clean else CLOUD_HZ[self.stride]
            self._submitted = self.serial
            self._next_cloud = monotonic() + 1 / hz
            if clean:
                if self._cameras is None:
                    self._cameras = ThreadPoolExecutor(3, thread_name_prefix="rgbd-filter")
                self._job = self._worker.submit(
                    enhanced_cloud, snapshots, self.stride, self.targets, self.table, self._history, self._cameras
                )
            else:
                self._job = self._worker.submit(build_cloud, snapshots, self.stride)
            self._job.add_done_callback(lambda done: self.post("_cloud", done))
        else:
            self._publish_cloud(build_cloud(snapshots, self.stride))

    def finish_cloud(self, job):
        if job is not self._job:
            return
        self._job = None
        try:
            result = job.result()
            if self.volume is not None:
                result, self.section_packet = result
            elif isinstance(result, tuple):
                result, self._history = result
        except Exception:
            logger.exception("Point cloud projection failed")
            self.section_packet = None
            result = {}
        self._publish_cloud(result)
        if (self.volume is not None or self.real_cloud and self.enhanced) and self.status == "live" and self.serial != self._submitted:
            self.draw(streaming=True)

    def _publish_cloud(self, result):
        self.cloud_id += 1
        self.n = sum(len(d.points if isinstance(d, Layer) else d[0]) for d in result.values())
        if self.n:
            if self.status == "live":
                self._updates.append(monotonic())
            clouds = {k: d if isinstance(d, Layer) else d[0] for k, d in result.items()}
            self.cloud_frames.append((self.cloud_id, clouds, self.stride))
        else:
            self.cloud_frames.clear()
        for k in self.clouds.keys() - result.keys():
            self.clouds.pop(k).remove()
        for k, data in result.items():
            if isinstance(data, Layer):
                points, colors, size = data.points, data.colors, data.size
            else:
                points, colors = data
                size = point_size(k, self.stride)
            if k in self.clouds:
                cloud = self.clouds[k]
                cloud.points = points
                cloud.colors = colors
                cloud.point_size = size
            else:
                self.clouds[k] = self.api.add_point_cloud(
                    "/rgbd/" + k + "/cloud",
                    points=points,
                    colors=colors,
                    point_size=size,
                    point_shape="circle",
                    point_shading="flat",
                    precision="float16",
                )

    def cloud_fps(self):
        now = monotonic()
        while self._updates and now - self._updates[0] > 2:
            self._updates.popleft()
        if self.status != "live" or len(self._updates) < 2 or now - self._updates[-1] > 0.7:
            return 0
        return round((len(self._updates) - 1) / max(0.001, self._updates[-1] - self._updates[0]), 1)

    def state(self, height):
        stamps = [v.frame.timestamp_ns for v in self.views.values()]
        return dict(
            available=bool(self.path or self.profile or self.isaac or self.host),
            live=bool(self.profile or self.isaac or self.host),
            status=self.status,
            inspect=self.inspect and self.pose is not None,
            within=self.pose is not None and CURRENT.accepts(self.pose),
            serial=self.serial,
            cloudFrame=self.cloud_id,
            cloudFps=self.cloud_fps(),
            enhanced=self.enhanced,
            fused=self.volume is not None,
            realCloud=self.real_cloud,
            enabled=self.enabled,
            points=getattr(self, "n", 0),
            stride=self.stride,
            densitySteps=list(CLOUD_HZ),
            point=None if self.point is None else np.round((self.point - [0, 0, height]) * 100, 2).tolist(),
            stamp=str(min(stamps) // 1000000) if stamps else None,
            skew=round((max(stamps) - min(stamps)) / 1e6, 2) if stamps else None,
            depths=[k for k, v in self.views.items() if has_depth(v.frame)],
            sdkDepth=[k for k, v in self.views.items() if is_live_frame(v.frame) and v.frame.sdk],
            movingDepth=[k for k, v in self.views.items() if is_live_frame(v.frame) and v.frame.moving],
            **self.options,
        )
