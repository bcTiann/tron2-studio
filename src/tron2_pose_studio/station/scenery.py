"""Obstacle library and matching Viser geometry. No server-side filenames from the browser."""

from base64 import b64decode
from dataclasses import replace
from io import BytesIO

import numpy as np
import trimesh
from scipy.spatial import QhullError

from ..reach.obstacles import Obstacle, geometry
from ..reach.world import World


def hull(fmt, encoded, unit):
    data = b64decode(encoded, validate=True)
    if len(data) > 4_000_000 or unit not in ("mm", "cm", "m"):
        raise ValueError
    try:
        if fmt == "obj":
            points = np.array(
                [line.split()[1:4] for line in data.splitlines() if line.split()[:1] == [b"v"]], float
            )
        elif fmt == "stl":
            points = trimesh.load(BytesIO(data), file_type="stl", force="mesh", process=False).vertices
        else:
            raise ValueError
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError
        shape = trimesh.convex.convex_hull(points)
        dims = shape.extents
        if len(shape.vertices) > 4096 or min(dims) <= 1e-8:
            raise ValueError
        local = (shape.vertices - shape.bounds.mean(axis=0)) / dims
        size = dims * {"mm": 0.1, "cm": 1.0, "m": 100.0}[unit]
        return Obstacle(
            "mesh",
            (45, 0, float(size[2] / 2)),
            tuple(size.tolist()),
            vertices=tuple(map(tuple, local.tolist())),
        )
    except (
        QhullError,
        TypeError,
        IndexError,
        AttributeError,
        RuntimeError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        raise ValueError from exc


class Scenery:
    def __init__(self, api, post):
        self.api = api
        self.post = post
        self.handles = []
        self.focus = -1
        self.drag = None
        self.generation = 0

    def action(self, task, v):
        op, i, *args = v
        obs = list(task.scene.obstacles)
        if type(i) != int:
            raise ValueError
        if op == "add":
            if len(obs) >= 20:
                raise ValueError
            kind = args[0]
            item = (
                hull(*args[1:])
                if kind == "mesh"
                else Obstacle(kind, (45, 0, 6), (10, 10, 12) if kind != "sphere" else (12, 12, 12))
            )
            i = len(obs)
            obs.append(item)
        elif op == "clearSelection":
            i = -1
        elif 0 <= i < len(obs):
            if op == "delete":
                obs.pop(i)
                i = min(len(obs) - 1, i)
            elif op == "set":
                center, size, yaw = args
                obs[i] = replace(obs[i], center=tuple(center), size=tuple(size), yaw=yaw)
            elif op == "drop":
                generation, pos = args
                if generation != self.generation or i != self.focus:
                    return task.scene
                center = (np.array(pos) - [0, 0, task.scene.height]) * 100
                obs[i] = replace(obs[i], center=tuple(center.round(3).tolist()))
            elif op != "select":
                raise ValueError
        else:
            raise ValueError
        scene = replace(task.scene, obstacles=tuple(obs))
        World(replace(task, scene=scene))
        self.focus = i
        self.paint(scene)
        return scene

    def paint(self, scene):
        self.generation += 1
        gen = self.generation
        for h in self.handles:
            h.remove()
        self.handles = []
        self.drag = None
        for j, obj in enumerate(scene.obstacles):
            pos, rot = obj.pose(scene.height)
            mesh = geometry(obj)
            h = self.api.add_mesh_simple(
                f"/fixtures/{j}",
                mesh.vertices,
                mesh.faces,
                position=pos,
                wxyz=rot,
                color=(255, 151, 75) if j == self.focus else (193, 113, 72),
                opacity=0.78,
            )
            self.handles.append(h)
            if j == self.focus:
                self.drag = self.api.add_transform_controls(
                    "/fixtureControl", position=pos, scale=0.11, disable_rotations=True, depth_test=False
                )
                self.handles.append(self.drag)

                def move(event, index=j):
                    if event.phase == "end":
                        self.post("obstacle", ["drop", index, gen, event.target.position])

                self.drag.on_update(move)

    def state(self, scene):
        return {
            "focus": self.focus,
            "items": [
                {"kind": o.kind, "center": o.center, "size": o.size, "yaw": o.yaw} for o in scene.obstacles
            ],
        }
