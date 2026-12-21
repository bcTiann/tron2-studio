"""Camera observations for manual target editing. No simulator scene queries or actuation."""
from base64 import b64encode
from collections import deque
from copy import deepcopy
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import _WRIST_TO_SDK_TCP_M
from ..tcp import SDK_FROM_TOOL


def pack(array, dtype="<u2"):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def camera_packet(view, spec, *, metadata_only=False):
    """Send capture-time optics. Fused depth travels separately in a binary packet."""
    f = view.frame
    h, w = f.rgb.shape[:2]
    sensor = getattr(f, "sensor", None)
    step = 1
    data = dict(k=f.matrix.ravel().tolist(), t=view.transform.ravel().tolist(), w=w, h=h,
                stamp=int(getattr(f, "depth_ns", f.timestamp_ns) // 1000000), step=step)
    if metadata_only:
        if sensor is not None:
            data["skew"] = abs(data["stamp"] - f.timestamp_ns / 1e6)
        elif getattr(f, "rays", None) is not None:
            data["dist"] = np.asarray(spec.distortion).reshape(-1).tolist()
        return data
    if sensor is not None:
        m = sensor.meta
        # The RGB-D worker already applies camera-local filtering and resets
        # history during motion. Keep raw Z16 exclusively for surface picking.
        raw = getattr(f, "display", sensor.raw)
        if raw is None:
            return data
        if raw is not sensor.raw:
            import cv2

            # Exclude isolated depth jumps before decimating. Keep the measured
            # depth at supported pixels, never fill a hole across an edge.
            delta = cv2.absdiff(raw, cv2.medianBlur(raw, 3))
            raw = cv2.bitwise_and(raw, raw, mask=cv2.inRange(delta, 0, 15 if m["name"] == "head" else 6))
        # RealSense depths live in their own optical frame. Never treat these
        # pixels as registered RGB, particularly on the stereo head.
        data.update(dk=m["k"], rot=m["rot"], trans=m["trans"],
                    skew=abs(m["depth_t"] - m["t"]) / 1e6 if "depth_t" in m else 0)
    else:
        if f.depth is None:
            return data
        raw = f.depth
        if getattr(f, "rays", None) is not None:
            data["dist"] = np.asarray(spec.distortion).reshape(-1).tolist()
        else:
            raw = np.nan_to_num(raw * 1000).clip(0, 65535)
    data.update(z=pack(raw), cols=raw.shape[1])
    return data


def select_surface(vision, name, serial, x, y, height):
    """Click in the frame actually shown. Never use a later pose to fill a stale click."""
    if not (0 <= x < 1 and 0 <= y < 1) or type(serial) is not int:
        raise ValueError
    view = next((vs[name] for i, vs in reversed(vision.depth_frames) if i == serial and name in vs), None)
    if view is None:
        raise ValueError
    try:
        return view.pick(x, y), "direct"
    except ValueError:
        pass
    f = view.frame
    rays = getattr(f, "rays", None)
    shape = f.depth.shape if f.depth is not None else getattr(f, "shape", None)
    if shape is None:
        raise ValueError
    h, w = shape
    u, v = int(x*w), int(y*h)
    ray = rays[v, u] if rays is not None else np.linalg.solve(f.matrix, [u, v, 1])
    origin = view.transform[:3, 3]
    direction = view.transform[:3, :3] @ ray
    if f.depth is not None:
        for radius in (2, 4, 7):
            z = f.depth[max(0,v-radius):v+radius+1, max(0,u-radius):u+radius+1]
            if rays is not None:
                z = z * .001
            z = z[(z > .035) & (z <= 2)]
            if z.size >= 4:
                # Do not interpolate between two surfaces at a foreground edge.
                if np.ptp(np.percentile(z, [10, 90])) <= .012:
                    return origin + direction * np.median(z), "near"
                break
    if abs(direction[2]) < 1e-6:
        raise ValueError
    distance = (height - origin[2]) / direction[2]
    if distance <= 0:
        raise ValueError
    return origin + direction * distance, "plane"


def support(vertices):
    """Link-local support vertices for lightweight silhouettes at any aperture."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(vertices)
    hull = pts[ConvexHull(pts).vertices]
    phi = np.arange(128) * 2.39996323
    z = np.linspace(-1, 1, len(phi))
    r = np.sqrt(1-z*z)
    dirs = np.array([np.cos(phi)*r, np.sin(phi)*r, z])
    return hull[np.unique((hull @ dirs).argmax(axis=0))]


def tool_parts(urdf, link, vertices):
    # The link transforms already include the scene's current opening.
    result = {}
    for key, xyz in vertices.items():
        t = urdf.get_transform(key, link) if key.startswith("grasper_") else np.eye(4)
        pts = xyz @ t[:3, :3].T + t[:3, 3] - _WRIST_TO_SDK_TCP_M
        name = key.split("_", 2)[-1].split("_Link")[0] if key.startswith("grasper_") else key.split("/")[-1]
        result[name] = SDK_FROM_TOOL.inv().apply(pts).round(5).tolist()
    return result


def signature(t):
    return (*t.tcp, *t.tool.as_quat(), t.offset, t.pivot, t.frame)


class EditHistory:
    """Per-arm edits of the virtual target only. No feedback, commands or plans."""
    def __init__(self):
        self.past, self.future = deque(maxlen=60), deque(maxlen=60)
        self.last = None
        self.anchor = None

    def record(self, before, key):
        now = monotonic()
        if not self.last or key != self.last[0] or now - self.last[1] > .42:
            self.past.append(before)
        self.future.clear()
        self.last = (key, now) if key else None

    def restore(self, t, redo):
        stack, reverse = (self.future, self.past) if redo else (self.past, self.future)
        if not stack:
            return False
        reverse.append((deepcopy(t), self.anchor))
        old, self.anchor = stack.pop()
        height = t.height
        # Offset, pivot and frame may still be inherited class defaults.
        t.__dict__.clear()
        t.__dict__.update(old.__dict__)
        t.height = height
        if t.frame == "table":
            t.origin = np.array([0., 0., height])
        self.last = None
        return True


def edit(station, value):
    action, side, args = value
    if station.side != side or station.teach or station.program.preview or station.dragging or station.vision.inspect:
        raise ValueError
    t = station.target
    hist = station.edits[side]
    if action == "history":
        if args not in ("undo", "redo"):
            raise ValueError
        if hist.restore(t, args == "redo"):
            station.invalidate()
        return
    before = deepcopy(t), hist.anchor
    key = None
    if action == "surface":
        name, serial, x, y = args
        try:
            p, kind = select_surface(station.vision, name, serial, x, y, t.grasp[2])
        except ValueError:
            station.notice = "noSurface"
            return
        t.tcp = p - t.shift
        hist.anchor = dict(point=p.tolist(), kind=kind, eye=name, serial=serial)
    elif action == "sample":
        point = np.asarray(args, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError
        t.tcp = point - t.shift
    elif action == "translate":
        axis, amount = args
        if axis not in ("z", "tool") or not np.isfinite(amount) or abs(amount) > 1:
            raise ValueError
        t.tcp = t.tcp + (t.tool.apply([amount, 0, 0]) if axis == "tool" else [0, 0, amount])
        key = axis
    elif action in ("plane", "ring"):
        if action == "plane":
            point = np.asarray(args, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError
            t.tcp[:2] += point - t.grasp[:2]
        else:
            quat = np.asarray(args, dtype=float)
            if quat.shape != (4,) or not np.isfinite(quat).all():
                raise ValueError
            t.drag(t.point.copy(), Rotation.from_quat(quat))
    else:
        raise ValueError
    hist.record(before, key)
    station.invalidate()
