"""Scene layers for the shared Viser viewport."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from viser.extras._urdf import _viser_name_from_frame

from .world import CAM_SIZE, PLATE, World, samples

COLORS = ((19, 173, 156), (255, 141, 45), (77, 127, 237), (162, 172, 189), (169, 103, 223))
VIEWS = {
    "斜视": (1.31, 0.83, 0.57),
    "俯视": (0.32, 0, 1.68),
    "侧视": (0.32, 1.87, -0.12),
    "正面": (1.95, 0, -0.18),
}


def camera_view(camera, name):
    camera.position = VIEWS[name]
    camera.look_at = (0.31, 0, -0.26)
    camera.up_direction = (-1, 0, 0) if name == "俯视" else (0, 0, 1)


def attachments(api, scene, urdf, calibrated):
    handles = []
    for letter, (center, quat) in zip("LR", scene.cameras):
        link = f"wrist_roll_{letter}_Link"
        mesh = trimesh.load(Path(scene.xml).parent.parent / "meshes" / (link + "_cam.STL"))
        pieces = mesh.split(only_watertight=False, repair=False)
        plate = next((m for m in pieces if m.extents[0] > 0.1 and m.bounds[1, 0] > 0.09), None)
        case = next((m for m in pieces if m.bounds[0, 0] > 0.04 and len(m.faces) > 500), None)
        if case is None:
            case = trimesh.creation.box(CAM_SIZE)
            case.vertices = Rotation.from_quat(quat, scalar_first=True).apply(case.vertices) + center
        elif calibrated:
            front = Rotation.from_euler("y", 15, degrees=True).apply([0, 0, -1])
            right = [0, 1 if letter == "L" else -1, 0]
            cad = np.column_stack((right, np.cross(front, right), front))
            local = (case.vertices - case.bounding_box_oriented.primitive.transform[:3, 3]) @ cad
            case.vertices = Rotation.from_quat(quat, scalar_first=True).apply(local) + center
        if plate is None:
            plate = trimesh.creation.box(PLATE[1]).apply_translation(PLATE[0])
        for root in ("/real", "/target"):
            parent = _viser_name_from_frame(urdf.scene, link, root + "/visual")
            for name, obj, color in (("D405", case, (38, 53, 68)), ("mount", plate, (131, 145, 165))):
                ghost = root == "/target"
                h = api.add_mesh_simple(
                    parent + "/" + name,
                    obj.vertices,
                    obj.faces,
                    color=(35, 130, 243) if ghost else color,
                    opacity=0.55 if ghost else 1.0,
                )

                if ghost:
                    handles.append(h)
    return handles


def category(pair, layer):
    hits = tuple(r[layer] for r in pair)
    if (
        layer == "C"
        and not all(hits)
        and any(r["status"] in {"invalid_start", "timeout", "review_failed"} for r in pair)
    ):
        return 4
    return {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}[hits]


class View:
    def __init__(self, server, scene, urdf, calibrated):
        api = self.api = server.scene
        camera_view(server.initial_camera, "斜视")
        self.root = api.add_frame("/reach", show_axes=False)
        self.table = api.add_box(
            "/reach/table",
            dimensions=scene.table_size,
            position=scene.table_center,
            color=(161, 180, 201),
            opacity=0.43,
        )
        self.control = api.add_transform_controls("/reach/goal", scale=0.12, depth_test=False)
        self.mark = api.add_icosphere("/reach/point", radius=0.013, color=(255, 176, 0))
        self.map = None
        self.path = self.tree = None
        self.cameras = attachments(api, scene, urdf, calibrated)
        # Children of /reach/table are local to the box centre in Viser.
        dx, dy, dz = np.asarray(scene.table_size) / 2
        self.edge = api.add_line_segments(
            "/reach/table/edge",
            np.array([[[-dx, -dy, dz], [-dx, dy, dz]]]),
            (92, 125, 147),
            thickness=2,
            thickness_units="screen",
        )

    def highlight(self, preview, side):
        # Keep the fixed arm and torso in their original colours in Reach.
        for h in (*preview._meshes, *self.cameras):
            h.visible = side is None or f"/proximal_pitch_{side[0].upper()}_Link/" in h.name

    def clear_map(self):
        if self.map is not None:
            self.map.remove()
        self.map = None

    def paint(self, task, rows, step, volume, layer, show_all, pick):
        self.clear_map()
        keys = []
        colors = []
        for point, pair in rows.items():
            c = category(pair, layer)
            if c != 3 or show_all:
                keys.append(point)
                colors.append(COLORS[c])
        if not keys:
            return
        mesh = (
            trimesh.creation.icosphere(subdivisions=1, radius=0.015)
            if volume
            else trimesh.creation.box((step * 0.0093, step * 0.0093, 0.002))
        )
        obj = self.map = self.api.add_batched_meshes_simple(
            "/reach/grid",
            mesh.vertices,
            mesh.faces,
            np.tile([1.0, 0, 0, 0], (len(keys), 1)),
            np.array([task.target(p) for p in keys]),
            batched_colors=np.array(colors, dtype=np.uint8),
            opacity=0.95,
            lod="off",
            cast_shadow=False,
        )

        @obj.on_click
        def click(event):
            if self.map is obj and event.instance_index is not None:
                pick(keys[event.instance_index])

    def clear_path(self):
        for h in (self.path, self.tree):
            if h is not None:
                h.remove()
        self.path = self.tree = None

    def trace(self, task, path, tree, show_tree):
        self.clear_path()
        world = World(task)
        pts = np.array([world.fk(q)[0] for q in samples(path)])
        self.path = self.api.add_line_segments(
            "/reach/path",
            np.stack((pts[:-1], pts[1:]), axis=1),
            (255, 164, 10),
            thickness=3,
            thickness_units="screen",
        )
        if tree:
            self.tree = self.api.add_line_segments(
                "/reach/tree",
                np.array(tree),
                (156, 123, 207),
                thickness=1,
                thickness_units="screen",
                visible=show_tree,
            )
