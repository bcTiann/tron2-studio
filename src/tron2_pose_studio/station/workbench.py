"""Estimate a level table from depth in base_Link, with no simulator object data."""

from dataclasses import dataclass, replace

import numpy as np

from ..client import PROTOCOL_JOINT_NAMES


@dataclass(frozen=True)
class Table:
    height: float
    edge: float
    yaw: float = 0.0
    enabled: bool = True

    def __post_init__(self):
        if not (-2 <= self.height <= 1 and 0 <= self.edge <= 3 and abs(self.yaw) <= np.pi / 2):
            raise ValueError("Invalid table dimensions")

    def install(self, station):
        # Two metres forward and four across cover the entire TRON2 arm envelope.
        station.scene = replace(
            station.scene,
            height=self.height,
            edge=self.edge,
            table_yaw=self.yaw,
            table_enabled=self.enabled,
            table_y=0.0,
            table_size=(2.0, 4.0, 0.03),
        )

    def state(self):
        return {
            "height": round(self.height * 100, 2),
            "edge": round(self.edge * 100, 2),
            "yaw": round(float(np.rad2deg(self.yaw)), 2),
            "enabled": self.enabled,
        }


def fit_table(frames):
    """Fit horizontal surface and nearest visible edge. Reject narrow, tilted or noisy patches."""
    p = np.concatenate(frames).astype(float)
    x, y, z = p.T
    p = p[(x > 0.015) & (x < 1.4) & (abs(y) < 0.92) & (z > -0.90) & (z < 0.2)]
    if len(p) < 200:
        raise ValueError("Not enough depth")
    # One vote per 1.5 cm voxel, so a nearby gripper cannot outvote the desk.
    key = np.floor(p / 0.015).astype(np.int32)
    _, idx = np.unique(key, axis=0, return_index=True)
    cells = p[idx]
    counts, bins = np.histogram(cells[:, 2], bins=np.arange(-1.2, 0.26, 0.006))
    smooth = np.convolve(counts, np.ones(5), mode="same")
    k = int(np.argmax(smooth))
    if smooth[k] < 150:
        raise ValueError("Missing horizontal surface")
    z0 = bins[k] + 0.003
    plane = cells[abs(cells[:, 2] - z0) < 0.017]
    if len(plane) < 150:
        raise ValueError("Insufficient support for desk or edge")
    height = float(np.median(plane[:, 2]))
    x, y, z = plane.T
    if min(np.ptp(x), np.ptp(y)) < 0.25:
        raise ValueError("Insufficient support for desk or edge")
    slopes = np.linalg.lstsq(np.c_[x, y, np.ones(len(x))], z, rcond=None)[0][:2]
    if np.linalg.norm(slopes) > 0.04:
        raise ValueError("Insufficient support for desk or edge")
    # Front envelope in transverse strips. Fit by consensus, not a single nearest pixel.
    xy = p[abs(p[:, 2] - height) < 0.013, :2]
    strip = np.floor(xy[:, 1] / 0.025)
    front = []
    for j in np.unique(strip):
        band = xy[strip == j]
        if len(band) >= 10 and np.ptp(band[:, 0]) >= 0.12:
            # Discard isolated foreground returns without trimming a wide visible edge.
            a = band[band[:, 0].argsort()]
            near = a[: max(3, int(len(a) * 0.02))]
            front.append(np.median(near, axis=0))
    if len(front) < 10:
        raise ValueError("Insufficient support for desk or edge")
    edge = np.asarray(front)
    i, j = np.triu_indices(len(edge), 1)
    d = edge[j] - edge[i]
    d = d[d[:, 1] > 0.18]
    if not len(d):
        raise ValueError("Insufficient support for desk or edge")
    normals = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    distance = normals @ edge.T
    mid = np.median(distance, axis=1)
    good = np.abs(distance - mid[:, None]) < 0.018
    inliers = edge[good[good.sum(axis=1).argmax()]]
    if len(inliers) < max(9, 0.6 * len(edge)) or np.ptp(inliers[:, 1]) < 0.23:
        # For a curved front use its local tangent, keeping a straight collision edge.
        front_x = np.quantile(edge[:, 0], 0.12)
        near = edge[edge[:, 0] < front_x + 0.033]
        if len(near) < 8 or np.ptp(near[:, 1]) < 0.17:
            raise ValueError("Insufficient support for desk or edge")
        inliers = near
    slope, _intercept = np.polyfit(inliers[:, 1], inliers[:, 0], 1)
    yaw = float(np.arctan(-slope))
    offset = float(np.quantile(edge @ [np.cos(yaw), np.sin(yaw)], 0.06))
    if 0.015 < offset < 1.1 and abs(yaw) < np.deg2rad(72):
        return Table(height, offset, yaw)
    raise ValueError("No reliable plane and near edge")


class SelfMask:
    """Local surface samples of articulated TRON2 meshes. Never crop the gap between jaws."""

    def __init__(self, scene):
        import mujoco as mj
        import trimesh
        from scipy.spatial import cKDTree

        from ..reach.world import Task, World

        self.world = w = World(Task(scene), include_table=False)
        m = w.m
        self.parts = []
        meshes = {}
        seen = set()
        for g in range(m.ngeom):
            if not m.geom_bodyid[g]:
                continue
            mesh = m.geom_dataid[g]
            body = m.body(m.geom_bodyid[g]).name
            pad = 0.004 if "grasper" in body else 0.009
            tree = None
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                # Visual and collision meshes often share the exact same pose.
                key = (m.geom_bodyid[g], mesh, *m.geom_pos[g], *m.geom_quat[g])
                if key in seen:
                    continue
                seen.add(key)
                if (mesh, pad) in meshes:
                    self.parts.append((g, m.geom_size[g].copy(), meshes[mesh, pad], pad))
                    continue
                a, b = m.mesh_vertadr[mesh], m.mesh_faceadr[mesh]
                surface = trimesh.Trimesh(
                    m.mesh_vert[a : a + m.mesh_vertnum[mesh]],
                    m.mesh_face[b : b + m.mesh_facenum[mesh]],
                    process=False,
                )
                points = trimesh.sample.sample_surface(
                    surface, max(500, int(4 * surface.area / pad**2)), seed=7
                )[0]
                tree = meshes[mesh, pad] = cKDTree(points)
            elif m.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
                continue
            self.parts.append((g, m.geom_size[g].copy(), tree, pad))
        self.ids = [m.joint(name).qposadr[0] for name in PROTOCOL_JOINT_NAMES]
        self.transforms = []
        self.key = None

    def update(self, q, openings):
        import mujoco as mj

        from ..gripper import drive_from_opening
        from ..self_collision import _CLAW_JOINTS

        key = (*q, *openings)
        if self.key == key:
            return
        self.key = key
        w = self.world
        w.d.qpos[self.ids] = q
        for letter, op in zip("LR", openings):
            for j, sign in _CLAW_JOINTS:
                w.d.joint(f"grasper_{letter}_{j}_Joint").qpos[0] = drive_from_opening(op / 100) * sign
        mj.mj_fwdPosition(w.m, w.d)
        from ..ik import _WRIST_TO_SDK_TCP_M
        from ..tcp import SDK_FROM_TOOL

        self.tips = []
        # Replaced, never mutated: each depth job keeps the exposure-time pose.
        self.hand_frames = {}
        for side in "LR":
            wrist = w.d.body(f"wrist_roll_{side}_Link")
            rotation = wrist.xmat.reshape(3, 3)
            position = wrist.xpos - w.base.xpos
            self.tips.append(position + rotation @ w.tip)
            self.hand_frames["left" if side == "L" else "right"] = (
                position + rotation @ _WRIST_TO_SDK_TCP_M,
                rotation @ SDK_FROM_TOOL.as_matrix(),
            )
        self.transforms = []
        for g, size, tree, pad in self.parts:
            xyz = w.d.geom_xpos[g] - w.base.xpos
            rot = w.d.geom_xmat[g].reshape(3, 3).copy()
            extent = abs(rot) @ size + pad
            self.transforms.append((xyz, rot, extent, size, tree, pad))

    def keep(self, xyz):
        keep = np.ones(len(xyz), bool)
        if not len(xyz):
            return keep
        x, y, z = np.ascontiguousarray(xyz.T)
        lo = np.array([x.min(), y.min(), z.min()])
        hi = np.array([x.max(), y.max(), z.max()])
        for center, rot, ext, size, tree, pad in self.transforms:
            if np.any(center + ext < lo) or np.any(center - ext > hi):
                continue
            idx = np.flatnonzero(
                keep
                & (abs(x - center[0]) < ext[0])
                & (abs(y - center[1]) < ext[1])
                & (abs(z - center[2]) < ext[2])
            )
            if not len(idx):
                continue
            local = np.einsum("ni,ij->nj", xyz[idx] - center, rot)
            if tree is None:
                keep[idx] = (abs(local) > size + pad).any(axis=1)
            else:
                keep[idx] = ~np.isfinite(tree.query(local, distance_upper_bound=pad)[0])
        return keep
