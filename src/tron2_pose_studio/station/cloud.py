"""Display-only real RGB-D processing. Never modify sensor depth or invent picks."""

from dataclasses import dataclass

import numpy as np

# Range in metres, spatial and temporal gates in inverse metres (proportional
# to stereo disparity). Wrist stereo has a much shorter baseline than the head.
PROFILES = {"head": (0.30, 1.40, 0.016, 0.022), "wrist": (0.065, 0.55, 0.085, 0.11)}
STEPS = {1: 0, 2: 1, 3: 1.6, 5: 2.6, 9: 4.5}


@dataclass
class History:
    stamp: int
    pose: np.ndarray
    disparity: np.ndarray


def filtered(view, name, previous):
    """Edge-aware inverse depth, requiring support from two other pixels."""
    import cv2

    f = view.frame
    z = f.depth
    lo, hi, spatial, temporal = PROFILES["head" if name == "head" else "wrist"]
    valid = cv2.inRange(z, lo, hi)
    inv = np.zeros(z.shape, np.float32)
    np.divide(1.0, z, out=inv, where=valid != 0)
    # Suppress isolated returns and flying pixels without eroding both sides
    # of every silhouette. A thin line with two neighbours still survives.
    padded = cv2.copyMakeBorder(inv, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    h, w = z.shape
    support = np.zeros(z.shape, np.uint8)
    for i in range(3):
        for j in range(3):
            if i != 1 or j != 1:
                diff = cv2.absdiff(inv, padded[i : i + h, j : j + w])
                support += diff <= spatial * 3
    inv[support < 2] = 0
    smooth = cv2.bilateralFilter(inv, 5, spatial, 1.45)
    smooth[inv == 0] = 0
    stamp = getattr(f, "depth_ns", f.timestamp_ns)
    pose = view.transform
    # Use capture time rather than arrival time. Never drag old surfaces
    # along with a moving camera or persist an invalid/revealed pixel.
    if (
            previous is not None and previous.disparity.shape == z.shape
            and 0 < stamp - previous.stamp < 200_000_000
            and np.linalg.norm(pose[:3, 3] - previous.pose[:3, 3]) < 0.00045
            and np.linalg.norm(pose[:3, :3] - previous.pose[:3, :3]) < 0.002):
        old = previous.disparity
        stable = cv2.compare(cv2.absdiff(smooth, old), temporal, cv2.CMP_LT)
        cv2.accumulateWeighted(old, smooth, 0.66, mask=stable)
    return History(stamp, pose.copy(), smooth)


@dataclass
class Layer:
    points: np.ndarray
    colors: np.ndarray
    measured: np.ndarray
    size: float


def layers(name, view, mask, stride, targets, table, history, rays):
    import cv2

    f = view.frame
    stamp = getattr(f, "depth_ns", f.timestamp_ns)
    h = history if history and history.stamp == stamp else filtered(view, name, history)
    # The frame's native aligned rays determine both the displayed point
    # and its corresponding unfiltered measurement.
    depth = np.zeros_like(h.disparity)
    np.divide(1.0, h.disparity, out=depth, where=h.disparity > 0)
    tr = view.transform.astype(np.float32)
    xyz = cv2.transform(rays, tr[:3, :3])
    xyz *= depth[..., None]
    xyz += tr[:3, 3]
    x, y, z = cv2.split(xyz)
    focus = np.zeros(depth.shape, bool)
    for u, v, w in targets:
        focus |= (x - u)**2 + (y - v)**2 + (z - w)**2 < 0.15**2
    # Separate splat sizes by range. Retain full native sampling around
    # either live hand and both yellow goals before sub-millimetre binning.
    group = np.where(focus, 1, 2).astype(np.uint8)
    group[~focus & (depth > 1.04)] = 3
    if table is not None:
        group[~focus & (np.abs(z - table) < 0.006)] = 3
    group[depth == 0] = 0
    factor = STEPS[stride]
    result = {}
    for level in (1, 2, 3):
        # A coarse pixel grid bounds the cost of voxel sorting for oversampled
        # regions. HD preserves all head pixels in the focus regions.
        grid = (1, 2, 3) if name == "head" else (1, 3, 5)
        step = max(1, int(factor * grid[level - 1]))
        rows, cols = np.nonzero(group[::step, ::step] == level)
        idx = (rows * depth.shape[1] + cols) * step
        if not len(idx):
            continue
        # Lower bound is the camera footprint at the representative depth.
        distance = float(np.median(depth.ravel()[idx[::32]]))
        pitch = distance / f.matrix[0, 0]
        cell = (0.00095, 0.0032, 0.005)[level - 1] * factor
        if cell > pitch * step * 1.05:
            # One existing depth sample per occupied voxel, never a centroid.
            a, b, c = (np.floor(t.ravel()[idx] / cell).astype(np.int32) for t in (x, y, z))
            code = (a.astype(np.int64) << 32) + (b.astype(np.int64) << 16) + c
            # Eliminate consecutive duplicates before the more expensive sort.
            run = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
            _, first = np.unique(code[run], return_index=True)
            first = run[first]
            idx = idx[first]
        points = xyz.reshape(-1, 3)[idx]
        if mask is not None:
            keep = mask.keep(points)
            idx, points = idx[keep], points[keep]
        if not len(idx):
            continue
        colors = f.rgb.reshape(-1, 3)[idx]
        raw = points + (points - tr[:3, 3]) * (f.depth.ravel()[idx] / depth.ravel()[idx] - 1)[:, None]
        size = float(np.clip(1.32 * max(pitch * step, cell), 0.00065, 0.018))
        result[f"{name}/{level}"] = Layer(points, colors, raw, size)
    return result, h
