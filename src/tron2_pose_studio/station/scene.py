"""A persistent Viser viewport. The yellow preview is independent of the IK arm."""

import numpy as np
from viser.extras import ViserUrdf

from ..client import PROTOCOL_JOINT_NAMES
from ..gripper import drive_from_opening
from ..ik import _WRIST_TO_SDK_TCP_M
from ..reach.view import View, camera_view
from ..reach.world import World, quat, samples

GOLD = (255, 192, 41)


def render(model, q, openings):
    joints = dict(zip(PROTOCOL_JOINT_NAMES, q, strict=True))
    for side, opening in zip("LR", openings, strict=True):
        joints[f"grasper_{side}_drive_Joint"] = drive_from_opening(opening / 100)
    model.update_cfg(np.array([joints.get(j, 0.0) for j in model.get_actuated_joint_names()]))


class ToolMesh:
    def __init__(self, api, urdf, cameras, letter):
        self.link = f"wrist_roll_{letter}_Link"
        self.root = api.add_frame("/tool/" + letter, show_axes=False, visible=False)
        from .camera_edit import support
        self.vertices = {}
        self.outlines = {}
        self.parts = {}
        for key, mesh in urdf.scene.geometry.items():
            if not key.startswith(f"grasper_{letter}_"):
                continue
            self.vertices[key] = support(mesh.vertices)
            self.parts[key] = api.add_mesh_simple(
                self.root.name + "/" + key,
                mesh.vertices,
                mesh.faces,
                color=GOLD,
                opacity=0.78,
                cast_shadow=False,
            )
        for h in cameras:
            if self.link in h.name:
                self.vertices[h.name] = support(h.vertices)
                api.add_mesh_simple(
                    self.root.name + "/" + h.name.split("/")[-1],
                    h.vertices,
                    h.faces,
                    color=GOLD,
                    opacity=0.66,
                    cast_shadow=False,
                )

    def articulate(self, urdf):
        from .camera_edit import tool_parts
        self.outlines = tool_parts(urdf, self.link, self.vertices)
        for key, handle in self.parts.items():
            transform = urdf.get_transform(key, self.link)
            handle.position = transform[:3, 3]
            handle.wxyz = quat(transform[:3, :3])


class Viewport:
    def __init__(self, server, scene, urdf, calibrated, post):
        self.server = server
        self.urdf = urdf
        api = self.api = server.scene
        api.set_up_direction("+z")
        server.gui.configure_theme(dark_mode=True, show_logo=False, show_share_button=False)
        self.rendered = {}
        self.camera_routes = []
        self.measured_path = None
        self.ghost = None
        self.ghost_key = None
        self.real = api.add_frame("/real", show_axes=False)
        self.blue = api.add_frame("/target", show_axes=False, visible=False)
        self.robot = ViserUrdf(server, urdf, root_node_name="/real")
        self.preview = ViserUrdf(
            server, urdf, root_node_name="/target", mesh_color_override=(0.09, 0.52, 1.0, 0.54)
        )
        self.view = v = View(server, scene, urdf, calibrated)
        v.table.color = (77, 111, 141)
        v.table.opacity = 0.22
        self.workbench = scene
        self.grid = api.add_grid(
            "/reach/table/grid",
            width=scene.table_size[0],
            height=scene.table_size[1],
            position=(0, 0, scene.table_size[2] / 2 + 0.0005),
            cell_size=0.05,
            section_size=0.25,
            cell_color=(63, 84, 105),
            section_color=(93, 122, 146),
            fade_distance=3,
            shadow_opacity=0,
        )
        self.base = api.add_frame("/base", axes_length=0.115, axes_radius=0.0025, visible=False)
        self.goal = {side: ToolMesh(api, urdf, v.cameras, side[0].upper()) for side in ("left", "right")}
        v.mark.radius = 0.006
        self.tcp = api.add_icosphere("/reach/tcp", radius=0.005, color=(69, 235, 216))
        self.line = api.add_line_segments(
            "/reach/offset", np.zeros((6, 2, 3)), GOLD, thickness=2, thickness_units="screen"
        )
        self.axis = api.add_frame("/joint", axes_length=0.115, axes_radius=0.003, visible=False)
        self.control = v.control
        self.control.scale = 0.15
        self.control.line_width = 3
        self.pose_key = None
        self.view_key = None
        self.path = None
        self.layers = {"robot": True, "ik": True, "goal": True, "table": True, "grid": True, "base": False}
        self.camera(server.initial_camera, "home", None)

        @self.control.on_update
        async def drag(e):
            post("drag", (e.phase, np.array(e.target.position), np.array(e.target.wxyz)))

        # Leave ordinary pointer-down events to PivotControls. A transparent
        # table must never capture a drag intended for the gripper.
        @api.on_click(modifier="shift")
        def pick(e):
            d = np.array(e.ray_direction)
            if self.joint_mode or not self.view.table.visible or abs(d[2]) < 1e-7:
                return
            depth = (self.workbench.height - e.ray_origin[2]) / d[2]
            hit = np.array(e.ray_origin) + d * depth
            if depth > 0 and all(self.workbench.above_table(100 * hit[0], 100 * hit[1], 0)):
                post("pick", hit[:2])

        self.joint_nodes = []
        self.joint_mode = None
        by_link = {name.replace("_Joint", "_Link"): i for i, name in enumerate(PROTOCOL_JOINT_NAMES)}
        for h in self.robot._meshes:
            for link in reversed(h.name.split("/")):
                if link in by_link:
                    self.joint_nodes.append((h, lambda event, i=by_link[link]: post("jointPick", i)))
                    break

    @staticmethod
    def closeup(camera, which, t, hand=None):
        center = t.grasp if hand is None else hand
        up = (0, 0, 1)
        if which == "graspTop":
            delta, up = (0, 0, 0.32), (1, 0, 0)
        elif which == "graspSide":
            delta = (0, -0.32, 0)
        elif which == "toolView":
            # Aim from the fingertip side, staying above the observed surface.
            axis = t.tool.apply([1, 0, 0])
            lateral = t.tool.apply([0, 0, 1])
            horizontal = axis[:2] if np.linalg.norm(axis[:2]) > 0.12 else lateral[:2]
            direction = horizontal / np.linalg.norm(horizontal)
            delta = np.array([0.255 * direction[0], 0.255 * direction[1], 0.15])
        else:
            delta = (0.24, 0.14 if center[1] >= 0 else -0.14, 0.15)
        camera.position = center + delta
        camera.look_at = center
        camera.up_direction = up

    @staticmethod
    def camera(camera, which, target):
        if which == "home":
            camera.position = (1.26, 0.58, 0.31)
            camera.look_at = (0.16, 0, -0.26)
            camera.up_direction = (0, 0, 1)
        elif which == "focus":
            camera.position = target.point + [0.43, 0.27, 0.23]
            camera.look_at = target.point
            camera.up_direction = (0, 0, 1)
        else:
            camera_view(camera, {"top": "俯视", "side": "侧视", "front": "正面"}[which])

    def _render(self, model, q, openings, force=False):
        # Camera packets arrive independently of joint changes. Each Viser
        # subtree retains its transforms, but all three share a URDF. Force
        # updates before reading FK from that shared model.
        key = (*q, *openings)
        if force or self.rendered.get(model) != key:
            render(model, q, openings)
            self.rendered[model] = key

    def context(self, scene, side, teach, selected, feedback=None):
        if self.joint_mode != teach:
            self.joint_mode = teach
            for node, callback in self.joint_nodes:
                if teach:
                    node.on_click(callback)
                else:
                    node.remove_click_callback(callback)
        if self.pose_key != scene:
            self._render(self.robot, scene.start, scene.openings, force=True)
            for mesh in self.goal.values():
                mesh.articulate(self.urdf)
            self.pose_key = scene
        self.real.visible = self.layers["robot"] or teach
        if self.workbench != scene:
            self.workbench = scene
            box = self.view.table
            box.dimensions = scene.table_size
            box.position = scene.table_center
            a = scene.table_yaw / 2
            box.wxyz = (np.cos(a), 0, 0, np.sin(a))
            dx, dy, dz = np.asarray(scene.table_size) / 2
            self.view.edge.points = np.array([[[-dx, -dy, dz], [-dx, dy, dz]]])
            self.grid.width, self.grid.height = scene.table_size[:2]
            self.grid.position = (0, 0, dz + 0.0005)
        self.view.table.visible = scene.table_enabled and self.layers["table"]
        self.grid.visible = scene.table_enabled and self.layers["grid"]
        self.base.visible = self.layers["base"]
        self.axis.visible = teach
        if teach:
            self._render(self.robot, scene.start, scene.openings, force=True)
            joint = self.urdf.joint_map[PROTOCOL_JOINT_NAMES[selected]]
            T = self.urdf.get_transform(joint.child)
            self.axis.position = T[:3, 3]
            self.axis.wxyz = quat(T[:3, :3])
        if feedback:
            # Ignore sub-pixel encoder noise on the grey mesh only. Compare
            # against the last rendered pose so small real steps accumulate.
            # Telemetry, camera extrinsics and planning use every reading.
            prev = self.rendered.get(self.robot)
            if (prev is None or prev[16:] != tuple(feedback.claws)
                    or any(abs(a - b) > 0.00015 for a, b in zip(prev, feedback.q))):
                self._render(self.robot, feedback.q, feedback.claws)
        elif not teach:
            self._render(self.robot, scene.start, scene.openings)
        for key, mesh in self.goal.items():
            mesh.root.visible = not teach and key == side and self.layers["goal"]

    def target(self, t, side, teach, mode, dragging):
        mesh = self.goal[side].root
        mesh.position = t.tcp - t.wrist.apply(_WRIST_TO_SDK_TCP_M)
        mesh.wxyz = t.wrist.as_quat(scalar_first=True)
        for h in (self.view.mark, self.tcp, self.line):
            h.visible = not teach
        self.view.mark.position = t.grasp
        self.tcp.position = t.tcp
        u = np.arange(12).reshape(6, 2, 1) / 11
        self.line.points = t.tcp + u * t.shift
        ctrl = self.control
        ctrl.visible = not teach and mode != "hide"
        ctrl.disable_rotations = mode == "move"
        ctrl.disable_axes = ctrl.disable_sliders = mode == "rotate"
        if not dragging:
            ctrl.position = t.point
            ctrl.wxyz = t.tool.as_quat(scalar_first=True)

    def show_ik(self, scene, side, q, in_motion):
        # Avoid drawing coincident blue and yellow geometry at the endpoint.
        hide_tip = self.layers["goal"] and not in_motion
        if self.view_key != (side, hide_tip):
            self.view.highlight(self.preview, side)
            if hide_tip:
                for h in (*self.preview._meshes, *self.view.cameras):
                    if "/grasper_" in h.name or h.name.endswith(("/D405", "/mount")):
                        h.visible = False
            self.view_key = (side, hide_tip)
        self.blue.visible = q is not None and self.layers["ik"]
        if q is not None:
            full = list(scene.start)
            i = 0 if side == "left" else 7
            full[i : i + 7] = q
            self._render(self.preview, full, scene.openings)

    def overlay(self, scene, side, q):
        if q is None:
            if self.ghost:
                self.ghost.visible = False
            return
        if self.ghost is None:
            self.ghost = self.api.add_frame("/compare", show_axes=False, visible=False)
            self.fixed = ViserUrdf(
                self.server,
                self.urdf,
                root_node_name="/compare",
                mesh_color_override=(0.95, 0.38, 0.87, 0.42),
            )
        key = (side, tuple(q), scene.openings)
        if key != self.ghost_key:
            self.ghost_key = key
            for h in self.fixed._meshes:
                h.visible = f"/proximal_pitch_{side[0].upper()}_Link/" in h.name and "/grasper_" not in h.name
            full = list(scene.start)
            start = 0 if side == "left" else 7
            full[start : start + 7] = q
            self._render(self.fixed, full, scene.openings)
        self.ghost.visible = True

    def show_pair(self, scene, active, other, q, moving):
        side = "right" if active == "left" else "left"
        mesh = self.goal[side].root
        mesh.position = other.tcp - other.wrist.apply(_WRIST_TO_SDK_TCP_M)
        mesh.wxyz = other.wrist.as_quat(scalar_first=True)
        mesh.visible = self.layers["goal"]
        hide = self.layers["goal"] and not moving
        if self.view_key != ("pair", hide):
            for h in (*self.preview._meshes, *self.view.cameras):
                h.visible = "/proximal_pitch_" in h.name and not (
                    hide and ("/grasper_" in h.name or h.name.endswith(("/D405", "/mount")))
                )
            self.view_key = ("pair", hide)
        self.blue.visible = q is not None and self.layers["ik"]
        if q is not None:
            self._render(self.preview, (*q, *scene.start[14:]), scene.openings)

    def pair_trace(self, tasks, path):
        self.trace(None, None)
        lines = []
        for i, (task, _) in enumerate(tasks):
            w = World(task)
            pts = np.array([w.fk(q[i * 7 : i * 7 + 7])[0] for q in samples(path)])
            self.camera_routes.append(pts.tolist())
            lines.append(np.stack([pts[:-1], pts[1:]], axis=1))
        self.path = self.api.add_line_segments(
            "/route", np.concatenate(lines), (50, 230, 157), thickness=3, thickness_units="screen"
        )

    def replay(self, pose, live):
        for mesh in self.goal.values():
            mesh.root.visible = False
        if live:
            self.show_full(pose)
        else:
            self.blue.visible = False
            self.real.visible = True
            self._render(self.robot, pose[:16], pose[16:])
            self.pose_key = None

    def show_full(self, pose):
        if self.view_key != "full":
            self.view.highlight(self.preview, None)
            self.view_key = "full"
        self.blue.visible = True
        self._render(self.preview, pose[:16], pose[16:])

    def tracking_trace(self, trail):
        if not trail or len(trail) < 2:
            if self.measured_path is not None:
                self.measured_path.remove()
                self.measured_path = None
            return
        # Keep the UI payload bounded. Full-rate joint feedback stays in the log.
        points = np.asarray(trail[:: max(1, len(trail) // 400)] + [trail[-1]])
        segments = np.stack((points[:-1], points[1:]), axis=2).reshape(-1, 2, 3)
        if self.measured_path is None:
            self.measured_path = self.api.add_line_segments(
                "/simulated_feedback", segments, (193, 135, 255), thickness=3, thickness_units="screen"
            )
        else:
            self.measured_path.points = segments

    def trace(self, task, path):
        self.camera_routes = []
        if self.path is not None:
            self.path.remove()
            self.path = None
        if path is not None:
            w = World(task)
            pts = np.array([w.fk(q)[0] for q in samples(path)])
            self.camera_routes = [pts.tolist()]
            self.path = self.api.add_line_segments(
                "/route",
                np.stack([pts[:-1], pts[1:]], axis=1),
                (50, 230, 157),
                thickness=3,
                thickness_units="screen",
            )
