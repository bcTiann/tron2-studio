"""Immutable obstacle geometry in base XY and height above table, units cm."""

from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Obstacle:
    kind: str
    center: tuple
    size: tuple
    yaw: float = 0.0
    vertices: tuple = ()

    def __post_init__(self):
        if (
            self.kind not in ("box", "sphere", "cylinder", "mesh")
            or len(self.center) != 3
            or len(self.size) != 3
        ):
            raise ValueError
        if not all(type(x) in (float, int) and abs(x) <= 500 for x in (*self.center, *self.size, self.yaw)):
            raise ValueError
        if min(self.size) < 0.1 or (self.kind == "mesh" and not self.vertices):
            raise ValueError

    def pose(self, height):
        return np.array(self.center) * 0.01 + [0, 0, height], Rotation.from_euler(
            "z", self.yaw, degrees=True
        ).as_quat(scalar_first=True)

    def install(self, spec, name, height, base):
        pos, rot = self.pose(height)
        x, y, z = np.array(self.size) * 0.005
        sizes = {"box": [x, y, z], "sphere": [x, 0, 0], "cylinder": [x, z, 0]}
        extra = {}
        if self.kind == "mesh":
            vertices = np.array(self.vertices) * np.array(self.size) * 0.01
            spec.add_mesh(name=name, uservert=vertices.ravel().tolist())
            extra["meshname"] = name
        else:
            extra["size"] = sizes[self.kind]
        kind = getattr(mj.mjtGeom, "mjGEOM_" + self.kind.upper())
        spec.worldbody.add_geom(name=name, type=kind, pos=base + pos, quat=rot, **extra)


@lru_cache(32)
def geometry(obj):
    import trimesh

    x, y, z = np.array(obj.size) * 0.01
    if obj.kind == "sphere":
        return trimesh.creation.icosphere(subdivisions=3, radius=x / 2)
    if obj.kind == "cylinder":
        return trimesh.creation.cylinder(radius=x / 2, height=z)
    if obj.kind == "mesh":
        return trimesh.convex.convex_hull(np.array(obj.vertices) * [x, y, z])
    return trimesh.creation.box([x, y, z])
