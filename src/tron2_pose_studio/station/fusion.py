"""Native-depth splats, occlusion-aware RGB and camera confidence selection.

Only mutually consistent measurements can refine the displayed geometry.
A pick always refers to a single current observation in the source camera.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cloud import PROFILES, STEPS, Layer


@lru_cache(maxsize=16)
def pattern(shape, step):
    y, x = np.indices((len(range(0, shape[0], step)), len(range(0, shape[1], step))))
    # A deterministic low-discrepancy pattern anchored in sensor coordinates.
    return ((x * .7548776662466927 + y * .5698402909980532) % 1).astype(np.float32)


def project(points, matrix, pose):
    """Base to pixel coordinates and optical Z (m), along the last axis."""
    import cv2

    r = pose[:3, :3].T
    cam = cv2.transform(points.reshape(-1, 1, 3), np.column_stack((r, -r @ pose[:3, 3])))
    x, y, z = cam.reshape(-1, 3).T
    scale = 1 / np.maximum(z, .001)
    return x * scale * matrix[0, 0] + matrix[0, 2], y * scale * matrix[1, 1] + matrix[1, 2], z


def texture(points, view):
    """Reject background samples that cannot see their RGB pixel."""
    import cv2

    f = view.frame
    u, v, z = project(points, f.matrix, view.transform)
    h, w = f.rgb.shape[:2]
    keep = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1) & (z > .035)
    # The head has a ~59 mm colour/depth baseline. Wrist sensors share
    # practically the same optical centre and have no appreciable parallax.
    if np.linalg.norm(f.sensor.meta["trans"]) > .001:
        x = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
        y = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
        front = f.depth[y, x]
        keep &= (front == 0) | (z <= front + .018)
    # cv2.remap has a signed 16-bit dimension limit. Pad to a 2D tile.
    count = len(u)
    pad = (-count) % 256
    xy = np.pad(np.column_stack((u, v)), ((0, pad), (0, 0))).reshape(-1, 256, 2)
    rgb = cv2.remap(np.ascontiguousarray(f.rgb), xy, None, cv2.INTER_LINEAR)
    return keep, rgb.reshape(-1, 3)[:count]


@dataclass
class Surface:
    pose: np.ndarray
    matrix: np.ndarray
    stamp: int
    moving: bool
    observed: np.ndarray
    support: np.ndarray
    view: object


def native_layers(name, view, mask, stride, targets, table, rays):
    import cv2

    f = view.frame
    m = f.sensor.meta
    depth = f.display
    lo, hi, *_ = PROFILES[name if name == "head" else "wrist"]
    valid = cv2.inRange(depth, lo * 1000, hi * 1000)
    # Drop speckles and returns unsupported by the current local surface.
    delta = cv2.absdiff(depth, cv2.medianBlur(depth, 3))
    limit = np.maximum(3, depth.astype(np.float32)**2 * (2.5e-5 if name == "head" else 8.5e-5))
    valid[delta > limit] = 0
    z = cv2.bitwise_and(depth, depth, mask=valid)
    z = cv2.bilateralFilter(z.astype(np.float32), 5, 9 if name == "head" else 4, 1.45)
    z[valid == 0] = 0
    z *= .001
    # Raw depth is along the rectified depth camera's Z axis. Convert to
    # base directly, without rounding onto the RGB pixel grid.
    ext = np.eye(4)
    ext[:3, :3] = np.asarray(m["rot"]).reshape(3, 3, order="F")
    ext[:3, 3] = m["trans"]
    tr = (view.transform @ ext).astype(np.float32)
    K = np.array(m["k"]).reshape(3, 3)
    recent = (valid != 0) & (f.sensor.raw > 0) & (cv2.absdiff(f.sensor.raw, depth) <= np.maximum(limit, 5))
    support = cv2.blur(valid, (9, 9))
    # Normalized convolution gives stable projected agreement inside a
    # surface. This is only used to score coverage, never to move points.
    observed = cv2.blur(z, (9, 9)) * 255000 / np.maximum(support, 1)
    surface = Surface(tr, K, f.depth_ns, f.moving, observed, support, view)
    xyz = cv2.transform(rays, tr[:3, :3])
    xyz *= z[..., None]
    xyz += tr[:3, 3]
    x, y, height = cv2.split(xyz)
    focus = np.zeros(z.shape, bool)
    for u, v, w in targets:
        focus |= (x - u)**2 + (y - v)**2 + (height - w)**2 < .15**2
    level_map = np.full(z.shape, 2, np.uint8)
    level_map[z > 1.04] = 3
    if table is not None:
        level_map[np.abs(height - table) < .006] = 3
    level_map[focus] = 1
    level_map[valid == 0] = 0
    factor = STEPS[stride]
    grid = (1, 2, 3) if name == "head" else (1, 3, 5)
    parts = {}
    for level, spacing in enumerate(grid, 1):
        step = max(1, int(factor * spacing))
        select = level_map[::step, ::step] == level
        cell = (.00095, .0032, .005)[level - 1] * factor
        if cell:
            pitch = z[::step, ::step] * (step / K[0, 0])
            select &= pattern(z.shape, step) < np.minimum(1., (pitch / cell)**1.32)
        row, col = np.nonzero(select)
        idx = (row * z.shape[1] + col) * step
        if not len(idx):
            continue
        points = xyz.reshape(-1, 3)[idx]
        if mask is not None:
            keep = mask.keep(points)
            points, idx = points[keep], idx[keep]
        if not len(idx):
            continue
        visible, rgb = texture(points, view)
        if not visible.any():
            continue
        points, idx = points[visible], idx[visible]
        raw = f.sensor.raw.ravel()[idx]
        measured = rays.reshape(-1, 3)[idx] * (raw.astype(np.float32) * .001)[:, None]
        measured = cv2.transform(measured[:, None], tr[:3]).reshape(-1, 3)
        measured[~recent.ravel()[idx]] = np.nan
        pitch = float(np.median(z.ravel()[idx[::32]])) * step / K[0, 0]
        size = float(np.clip(1.32 * max(pitch, cell), .00065, .018))
        parts[f"{name}/{level}"] = Layer(points, rgb[visible], measured, size)
    return parts, surface


def overlap(points, other, age):
    """Estimate shared visibility using the other camera's optical depth."""
    x, y, z = project(points, other.matrix, other.pose)
    h, w = other.observed.shape
    u, v = np.rint(x).astype(np.int32), np.rint(y).astype(np.int32)
    idx = np.flatnonzero((z > .035) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    u, v = u[idx], v[idx]
    gap = np.abs(other.observed[v, u] - z[idx] * 1000)
    support = other.support[v, u] * np.float32(1 / 255.)
    # Confidence fades to zero across a depth edge or an unsupported patch.
    weight = np.clip((24 - gap) / 14, 0., 1.) * np.clip((support - .55) * 3, 0., 1.)
    valid = (weight > 0) & (other.view.frame.sensor.raw[v, u] != 0)
    idx = idx[valid]
    freshness = 1 / (1 + age * (30 if other.moving else 2))
    residual = other.observed[v[valid], u[valid]] * .001 - z[idx]
    return idx, weight[valid] * freshness * other.matrix[0, 0] / z[idx], residual


def combine(parts, surfaces, pool=None):
    """Fuse visible colour by footprint, support and freshness, not winner-take-all.

    Geometry is refined only within 3 mm of agreement. Retain the original
    point and reject colour transfer on occlusions or unobserved surfaces.
    """
    if len(surfaces) < 2:
        return parts
    newest = max(s.stamp for s in surfaces.values())

    def fuse(item):
        key, layer = item
        name = key.split("/")[0]
        src = surfaces[name]
        points = layer.points
        weights = src.matrix[0, 0] / np.linalg.norm(points - src.pose[:3, 3], axis=1)
        accum = layer.colors * weights[:, None]
        adjusted = None
        for k, other in surfaces.items():
            # Wrist images resolve fine detail. Do not replace it with coarser
            # head texture, or let a delayed camera colour a moving surface.
            moving = src.moving or other.moving
            if k in (name, "head") or abs(src.stamp - other.stamp) > (35_000_000 if moving else 150_000_000):
                continue
            idx, weight, delta = overlap(points, other, (newest - other.stamp) / 1e9)
            if not len(idx):
                continue
            weight = np.minimum(weight, weights[idx])
            visible, rgb = texture(points[idx], other.view)
            residual = np.max(np.abs(rgb.astype(np.float32) - layer.colors[idx]), axis=1)
            weight *= visible * (1 / (1 + (residual / 26.)**2))
            accum[idx] += rgb * weight[:, None]
            weights[idx] += weight
            # Continuous robust loss at the agreement boundary avoids
            # swapping surfaces when the relative calibration is uncertain.
            match = (np.abs(delta) < .003) & (weight > 0) & np.isfinite(layer.measured[idx, 0])
            if match.any():
                if adjusted is None:
                    adjusted = points.copy()
                ids = idx[match]
                dz = delta[match]
                dz *= (1 - (dz / .003)**2) * weight[match] / weights[ids]
                adjusted[ids] += dz[:, None] * other.pose[:3, 2]
        colors = np.rint(accum / weights[:, None]).astype(np.uint8)
        return key, Layer(points if adjusted is None else adjusted, colors, layer.measured, layer.size)

    return dict((pool.map if pool else map)(fuse, parts.items()))
