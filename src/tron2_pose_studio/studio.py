"""Local DACH TRON2A teach pendant. Editing a target never dispatches an SDK command."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from math import isfinite
from queue import Empty, SimpleQueue
from threading import Event, RLock, Thread
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
from viser import Icon
from viser.extras import ViserUrdf

from .client import (
    PROTOCOL_JOINT_NAMES,
    Tron2MotionRejection,
    Tron2OfficialClient,
)
from .gripper import drive_from_opening
from .ik import _OEM_BOUNDS_RAD, IKUnreachable, Tron2EndpointIK
from .prepare import OPENPI, PARK, PARK_RAD, PREPARE_PATHS, PreparePath, near
from .presets import Pose, read_presets, write_presets
from .tcp import REFERENCE, orientation_text, parse_target, reference_pose, sdk_pose, vector_text

SIDES = ("left", "right")
SIDE_LABELS = {"left": "左", "right": "右"}
ARM_NAMES = (
    "肩俯仰 Shoulder Pitch",
    "肩横滚 Shoulder Roll",
    "肩偏航 Shoulder Yaw",
    "肘俯仰 Elbow Pitch",
    "腕偏航 Wrist Yaw",
    "腕俯仰 Wrist Pitch",
    "腕横滚 Wrist Roll",
)
ARM_AXES = {"left": slice(0, 7), "right": slice(7, 14)}
HEAD_BOUNDS = ((-np.pi / 4, np.pi / 3), (-1.57, 1.57))
CLAW_STATE_REQUEST = "request_get_limx_2fclaw_state"
CLAW_WAIT_S = 2.5
CLAW_POLL_S = 0.10
CLAW_READ_TIMEOUT_S = 0.25
CLAW_STABLE_S = 0.30
CLAW_OPENING_BAND = 1.0
ACTIONS = {
    "left": "执行左臂 MoveJ",
    "right": "执行右臂 MoveJ",
    "arms": "执行双臂 MoveJ",
    "head": "执行头部 MoveH",
    "claws": "执行双夹爪",
    "all": "全部下发",
    "path": "按顺序下发 MoveJ",
}


OFFLINE_POSE = Pose.read(np.r_[PARK_RAD, 1.0383, 0.2475], [0, 0])


@dataclass(frozen=True)
class Job:
    action: str
    poses: tuple[Pose, ...]
    duration: float
    connection_epoch: int
    prepare: PreparePath | None = None
    cancelled: Event = field(default_factory=Event, compare=False, repr=False)


def valid_claw_opening(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= 100


def read_claws(client, timeout: float) -> tuple[float, dict]:
    data = client.request(CLAW_STATE_REQUEST, {}, timeout_sec=timeout)["data"]
    if not isinstance(data, dict) or data.get("result") != "success":
        raise RuntimeError(f"Gripper feedback rejected by controller: {data}")
    stamp = data.get("timestamp")
    if type(stamp) not in (int, float) or not isfinite(stamp):
        raise RuntimeError(f"Invalid SDK gripper feedback timestamp: {data}")
    return float(stamp), data


@dataclass
class ClawReadback:
    goal: int
    initial: float | None = None
    measured: float | None = None
    started_moving: bool = False
    steady_since: float | None = None
    low: float = 0.0
    high: float = 0.0
    status: str | None = None
    error: Exception | None = None

    def observe(self, opening: float, now: float):
        self.measured = opening
        self.error = None
        self.status = None
        if self.initial is None:
            self.initial = opening
            return
        distance = abs(opening - self.goal)
        if distance <= CLAW_OPENING_BAND:
            self.status = "到达目标"
            self.steady_since = None
            return
        self.started_moving |= abs(self.initial - self.goal) - distance > CLAW_OPENING_BAND
        if not self.started_moving:
            return
        low, high = min(self.low, opening), max(self.high, opening)
        if self.steady_since is None or high - low > CLAW_OPENING_BAND:
            self.steady_since, self.low, self.high = now, opening, opening
            return
        self.low, self.high = low, high
        if now - self.steady_since >= CLAW_STABLE_S:
            self.status = "开度已稳定"

    def summary(self, side: str) -> str:
        label = f"{SIDE_LABELS[side]}夹爪"
        actual = f"实测 {self.measured:.1f}%" if self.measured is not None else "无新开度反馈"
        status = self.status or "未在时限内达到目标或确认稳定"
        detail = f" · {show_error(self.error)}" if self.error is not None else ""
        return f"{label} · {status} · 请求 {self.goal}% · {actual}{detail}"


class ReadOnlyClient(Tron2OfficialClient):
    """Prevent any write from reaching the transport during read-only acceptance."""

    def _send_request(self, title, data, guid):
        if title not in {
            "request_get_joint_state",
            "request_get_move_pose",
            CLAW_STATE_REQUEST,
        }:
            raise RuntimeError(f"只读模式禁止 SDK 请求 {title}")
        super()._send_request(title, data, guid)


class Studio:
    def __init__(self, server, args, calibration, urdf, camera_config):
        self.server = server
        self.args = args
        self.camera_config = camera_config
        self.calibration = calibration
        self.pending_ik = False
        self.pristine = args.initial_preview is None
        self.ik = Tron2EndpointIK(calibration, args.collision_xml)
        self.lock = RLock()
        self.stop = Event()
        self.ik_wake = Event()
        self.ik_request = None
        self.revision = 0
        self.epoch = 0
        self.ghost = OFFLINE_POSE
        self.live: Pose | None = None
        self.live_tcp = None
        self.samples = 0
        self.want_connection = args.connect
        self.moving = False
        self.active_job = None
        self.jobs: SimpleQueue[Job] = SimpleQueue()
        self.draft: list[Pose] = []
        self.presets = read_presets(args.preset_file, args.robot_id)
        self.workers: list[Thread] = []
        self.camera_worker: Thread | None = None

        server.scene.set_up_direction("+z")
        server.initial_camera.position = (1.57, -0.78, 0.33)
        server.initial_camera.look_at = (0.10, 0.0, -0.245)
        server.scene.add_grid(
            "/workspace",
            width=2.4,
            height=2.4,
            position=(0, 0, -0.91),
            cell_size=0.1,
            section_size=0.5,
            cell_color=(207, 217, 231),
            section_color=(165, 185, 211),
            fade_distance=1.55,
            shadow_opacity=0,
        )
        self.live_root = server.scene.add_frame("/real", show_axes=False, visible=args.offline)
        self.ghost_root = server.scene.add_frame("/target", show_axes=False)
        self.solid = ViserUrdf(server, urdf, root_node_name="/real")
        self.preview = ViserUrdf(
            server, urdf, root_node_name="/target", mesh_color_override=(0.075, 0.47, 1.0, 0.45)
        )
        self.gizmos = {
            side: server.scene.add_transform_controls(
                f"/tcp/{side}", scale=0.14, visible=False, depth_test=False
            )
            for side in SIDES
        }
        self.target_frames = {}
        self.target_labels = {}
        self.live_frames = {}
        self.grasp_frames = {}
        for side in SIDES:
            key = side[0].upper()
            self.target_frames[side] = server.scene.add_frame(
                f"/target/tcp_{side}",
                axes_length=0.061,
                axes_radius=0.002,
                origin_radius=0.013,
                origin_color=(36, 128, 255),
            )
            self.target_labels[side] = server.scene.add_label(
                f"/target/label_{side}",
                f"  {key} · TCP  ",
                anchor="bottom-center",
                font_screen_scale=0.87,
            )
            self.live_frames[side] = server.scene.add_frame(
                f"/real/tcp_{side}",
                axes_length=0.044,
                axes_radius=0.0013,
                origin_radius=0.009,
                origin_color=(12, 208, 161),
                visible=False,
            )
            self.grasp_frames[side] = server.scene.add_frame(
                f"/target/grasp_{side}",
                axes_length=0.04,
                axes_radius=0.0015,
                origin_radius=0.008,
                origin_color=(255, 170, 35),
                visible=False,
            )
        self.build_gui()
        self.render(self.solid, OFFLINE_POSE)
        initial = OFFLINE_POSE
        if args.initial_preview is not None:
            preview = json.loads(args.initial_preview.read_text())
            initial = Pose.read(preview["q_rad"], preview["gripper_percent"])
            if initial.claws is None or preview["robot_accid"] != args.robot_id:
                raise ValueError("预览需要设备编号一致的关节与夹爪数据。")
        self.set_ghost(initial)
        if args.initial_preview is not None:
            self.ik_status.content = "已恢复上次蓝色目标 · 未下发"
        self.reach = None
        if getattr(args, "reach", False):
            from .reach.panel import ReachPanel

            self.reach = ReachPanel(self, urdf)
        server.on_client_disconnect(self.disconnect_if_unused)

    def build_gui(self):
        gui = self.server.gui
        gui.configure_theme(
            control_width="medium", show_share_button=False, show_logo=False, brand_color=(32, 107, 234)
        )
        gui.main_panel.dock_right()
        if getattr(self.args, "reach", False):
            self.workspace = gui.add_dropdown("工作区", ("Reach · 可达性", "Plan · 轨迹", "Teach · 示教"))
            self.teach_group = gui.add_folder(None, visible=False)
            with self.teach_group:
                self.build_teach(gui)
            self.teach_panel.visible = False
        else:
            self.build_teach(gui)

    def build_teach(self, gui):
        gui.add_html("""
        <style>
        .mantine-Button-root {border-radius:7px; font-weight:550}
        .mantine-TextInput-input,.mantine-NumberInput-input {font-variant-numeric:tabular-nums}
        .mantine-Text-root:has(label) {letter-spacing:0!important; line-height:1.22!important}
        .mantine-Flex-root:has(>div>.mantine-TextInput-root) {display:block}
        .mantine-Flex-root:has(>div>.mantine-TextInput-root)>div:first-child {margin-bottom:4px;width:auto!important}
        .mantine-TextInput-input {font:11.5px ui-monospace,monospace;letter-spacing:-.25px}
        .mantine-Flex-root:has(.mantine-Slider-root)>div:has(>p>label) {width:7.8em!important}
        .mantine-Flex-root:has(.mantine-Slider-root) label {white-space:pre-line;font-size:11.5px}
        .mantine-Slider-root+.mantine-NumberInput-root {width:3.8rem!important}
        .mantine-Slider-markLabel {font-size:10px!important}
        .pose-title {margin:4px 10px 12px;padding:10px 14px;border-radius:11px;
          background:linear-gradient(110deg,#112440,#164688);color:white;line-height:1.55}
        .pose-title b {font-size:18px;letter-spacing:.5px}
        .pose-title small {color:#a9ccff;font:600 10px monospace;letter-spacing:1.8px}
        .pose-meta {font-size:12px;line-height:1.65;color:#516580;margin:4px 10px 10px}
        .pose-read {padding:9px 11px;background:#eef5ff;color:#194a93;border-radius:8px;
          margin:0 10px 10px;font:12px/1.65 ui-monospace,monospace}
        </style>
        <div class="pose-title"><small>TRON2 &nbsp; / &nbsp; DACH</small><br><b>关节示教</b>　Joint Control</div>
        """)
        if not self.args.offline:
            mode = "只读 · Read only" if self.args.read_only else "真机控制 · Hardware control"
            color = "#07735d" if self.args.read_only else "#b44214"
            gui.add_html(
                f'<div class="pose-meta" style="color:{color}"><b>{mode}</b>　{self.args.robot_id}</div>'
            )
        self.connection = gui.add_checkbox(
            "连接 SDK",
            self.want_connection,
            disabled=self.args.offline,
            visible=not getattr(self.args, "reach", False),
        )
        self.connection.on_update(self.toggle_connection)
        mode = "离线 · 实心模型为停车参考姿态" if self.args.offline else "SDK 已断开"
        if getattr(self.args, "reach", False) and not self.args.offline:
            mode = "仅在规划页点击读取时获取快照 · 示教不连接 SDK"
        self.connection_status = gui.add_markdown(mode)
        self.copy = gui.add_button("将蓝色目标对齐真机", icon=Icon.REFRESH)
        self.copy.on_click(self.copy_live)
        self.action_status = gui.add_markdown("")
        self.cancel_button = gui.add_button(
            "停止后续段 · Stop sequence",
            color="red",
            visible=False,
            hint="只停止尚未下发的动作。已发送的动作由控制器继续执行。",
        )
        self.cancel_button.on_click(self.cancel_remaining)
        self.action_buttons = {}

        panel = self.teach_panel = gui.add_panel()
        panel.dock_left()
        with panel.add_tab("末端位姿", icon=Icon.TARGET):
            gui.add_html("""
            <div class="pose-title"><small>BASE_LINK &nbsp; / &nbsp; IK</small><br><b>末端示教</b>　TCP Pose</div>
            <div class="pose-meta"><b style="color:#216ee9">● 蓝色目标</b>　<b style="color:#018369">● 实测 TCP</b>　<b style="color:#b46b00">● 工具抓取点</b></div>
            """)
            self.arm = gui.add_dropdown("操作手臂", ("左臂 Left", "右臂 Right"))
            options = tuple(REFERENCE)
            if getattr(self.args, "reach", False):
                options += ("自定义前移",)
            self.reference = gui.add_dropdown(
                "参考点",
                options,
                initial_value=options[1] if getattr(self.args, "reach", False) else options[0],
            )
            if getattr(self.args, "reach", False):
                self.custom_offset = gui.add_number("前移 mm", 42.0, step=0.1, visible=False)
                self.custom_offset.on_update(self.change_reference)
            self.arm.on_update(self.change_reference)
            self.reference.on_update(self.change_reference)
            self.readout = gui.add_html("")
            self.measured = gui.add_html("", visible=False)
            self.position = gui.add_text("X Y Z (m)", "")
            self.orientation = gui.add_text("W X Y Z", "")
            self.position.on_update(self.edit_input)
            self.orientation.on_update(self.edit_input)
            self.convention = gui.add_html("")
            gui.add_button("求解 IK · 预览蓝色目标", icon=Icon.FOCUS_2).on_click(self.solve_input)
            gui.add_button("从蓝色目标回填", icon=Icon.ARROW_BACK_UP, color="gray").on_click(self.reset_input)
            self.drag = gui.add_checkbox("拖拽选中臂", False)
            self.drag.on_update(self.toggle_drag)
            for side, handle in self.gizmos.items():

                @handle.on_update
                async def receive_drag(event, side=side):
                    self.request_ik(event, side)

            self.ik_status = gui.add_markdown("")
            gui.add_divider()
            self.duration = gui.add_slider("运动时长 (s)", min=1.0, max=8.0, step=0.1, initial_value=3.0)
            for side in SIDES:
                self.add_execution(gui, side)
            gui.add_html(
                '<div class="pose-meta">单臂执行时另一臂保持实测角度。MoveJ 按关节插值，执行前请检查沿途净空。</div>'
            )

        with gui.add_folder("真机执行 · 多部位", expand_by_default=False):
            for action in ("arms", "head", "claws", "all"):
                self.add_execution(gui, action)
        with gui.add_folder("开机 Prepare 与停车", expand_by_default=False):
            gui.add_markdown(
                "从实测关节选择路径，确认后按顺序下发双臂 MoveJ。"
                "头部和夹爪保持原位。执行前确认桌边及两侧净空。"
            )
            self.prepare_status = gui.add_markdown("")
            self.prepare_buttons = {}
            for name, path in PREPARE_PATHS.items():
                label = "回停车位" if name == PARK else f"Prepare · {path.title}"
                button = gui.add_button(label, color="orange")
                button.on_click(lambda event, name=name: self.confirm(event, "path", prepare_name=name))
                self.prepare_buttons[name] = button

        with gui.add_folder("实测数据 · Feedback", expand_by_default=False):
            self.live_status = gui.add_markdown("")
        self.build_joints(gui)
        self.build_presets(gui)

    def build_joints(self, gui):
        self.joints = []
        index = 0
        groups = [
            ("左臂 7 轴 · Left Arm", ARM_NAMES, tuple(zip(*_OEM_BOUNDS_RAD["left"]))),
            ("右臂 7 轴 · Right Arm", ARM_NAMES, tuple(zip(*_OEM_BOUNDS_RAD["right"]))),
            ("头部 2 轴 · Head", ("头俯仰 Head Pitch", "头偏航 Head Yaw"), HEAD_BOUNDS),
        ]
        for group, names, bounds in groups:
            with gui.add_folder(group, expand_by_default=True):
                for axis, (name, bound) in enumerate(zip(names, bounds, strict=True), 1):
                    lo, hi = np.rad2deg(bound)
                    chinese, english = name.split(" ", 1)
                    slider = gui.add_slider(
                        f"{axis}  {chinese} (°)\n{english}",
                        min=float(lo),
                        max=float(hi),
                        step=0.1,
                        marks=tuple((float(v), f"{v:.0f}°") for v in (lo, hi)),
                        hint=PROTOCOL_JOINT_NAMES[index],
                        initial_value=float(np.rad2deg(self.ghost.q[index])),
                    )
                    slider.precision = 2

                    @slider.on_update
                    async def update_joint(event, index=index):
                        self.edit_ghost(event, index, claw=False)

                    self.joints.append(slider)
                    index += 1
        with gui.add_folder("双夹爪 · Grippers", expand_by_default=True):
            self.claws = []
            for index, side in enumerate(SIDES):
                slider = gui.add_slider(
                    f"{SIDE_LABELS[side]}夹爪 (%)\n{side.title()} Gripper",
                    min=0,
                    max=100,
                    step=1,
                    initial_value=0,
                )

                @slider.on_update
                async def update_claw(event, index=index):
                    self.edit_ghost(event, index, claw=True)

                self.claws.append(slider)

    def build_presets(self, gui):
        with gui.add_folder("姿态与多段预设", expand_by_default=False):
            self.preset_status = gui.add_markdown("")
            self.selected = gui.add_dropdown(
                "预设", options=[*PREPARE_PATHS, *self.presets], initial_value=OPENPI
            )
            self.selected.on_update(lambda event: self.update_steps())
            self.step = gui.add_dropdown("预览段", options=["1"], initial_value="1")
            gui.add_button("加载到虚影预览").on_click(self.preview_step)
            self.action_buttons["path"] = gui.add_button(ACTIONS["path"])
            self.action_buttons["path"].on_click(lambda event: self.confirm(event, "path"))
            self.name = gui.add_text("保存名称", "")
            self.source = gui.add_dropdown("保存来源", options=["虚影", "真机"])
            gui.add_button("保存单姿态").on_click(self.save_single)
            gui.add_button("添加为下一段").on_click(self.add_step)
            gui.add_button("保存多段路径").on_click(self.save_path)
            gui.add_button("清空待保存路径").on_click(self.clear_draft)
            self.draft_status = gui.add_markdown("待保存路径 · 0 段")
        self.update_steps()

        with gui.add_folder("头相机", expand_by_default=False):
            self.camera = gui.add_button(
                "拍摄头相机 · 投影 TCP", icon=Icon.CAMERA, disabled=self.camera_config is None
            )
            self.camera.on_click(self.request_camera)
            self.camera_status = gui.add_markdown(
                "" if self.camera_config else "启用相机需指定标定目录、标定包和相机主机。"
            )
            self.camera_image = gui.add_image(
                np.zeros((1, 1, 3), dtype=np.uint8), visible=False, format="jpeg"
            )

    def start(self):
        self.workers = [Thread(target=self.ik_loop, name="preview-ik", daemon=True)]
        if not self.args.offline and not getattr(self.args, "reach", False):
            self.workers.append(Thread(target=self.robot_loop, name="sdk", daemon=True))
        for worker in self.workers:
            worker.start()

    def close(self):
        self.stop.set()
        self.ik_wake.set()
        if getattr(self, "reach", None):
            self.reach.close()
        for worker in self.workers:
            worker.join(timeout=6.0)
        if self.camera_worker is not None:
            self.camera_worker.join(timeout=10.0)

    def can_submit_motion(self) -> bool:
        return (
            self.live is not None
            and self.want_connection
            and not (self.args.read_only or self.args.offline or self.moving or self.stop.is_set())
        )

    def update_buttons(self):
        connected = self.live is not None and self.want_connection
        self.measured.visible = connected and self.live_tcp is not None
        if self.measured.visible:
            measured = getattr(self.live_tcp, f"{self.side}_pos")
            self.measured.content = (
                f'<div class="pose-read" style="background:#e9faf5;color:#036954">'
                f"{SIDE_LABELS[self.side]}臂 · 实测 TCP　XYZ (m)<br><b>{vector_text(measured, 5)}</b></div>"
            )
        self.copy.disabled = not connected
        can_move = self.can_submit_motion()
        self.cancel_button.visible = self.moving
        self.cancel_button.disabled = self.active_job is None or self.active_job.cancelled.is_set()
        for action, button in self.action_buttons.items():
            button.disabled = not can_move or (self.pending_ik and action in (*SIDES, "arms", "all"))
            if action in SIDES:
                button.visible = action == self.side

        lines = []
        for name, button in self.prepare_buttons.items():
            path = PREPARE_PATHS[name]
            stage = path.stage(self.live.q[:14]) if connected else None
            finished = stage == len(path.labels)
            button.disabled = not can_move or finished
            if self.args.offline or self.args.read_only:
                status = "可在预设中逐段预览"
            elif not connected:
                status = "等待 SDK 关节反馈"
            elif self.moving:
                status = "执行中，进度见下方"
            elif finished:
                status = "已在停车位" if name == PARK else "已到待命位"
            elif path.needs_tcp(self.live.q[:14]) and self.live_tcp is None:
                status = "下发前会读取 TCP 并选择路径"
            else:
                moves = path.plan(self.live.q[:14], self.live_tcp)
                status = f"可下发 {len(moves)} 段 · {moves[0].label}"
            lines.append(f"**{path.title}** · {status}")
        content = "  \n".join(lines)
        if self.prepare_status.content != content:
            self.prepare_status.content = content

    def cancel_remaining(self, event):
        with self.lock:
            if self.active_job is None:
                return
            self.active_job.cancelled.set()
            self.action_status.content = "已停止后续下发。控制器已接收的动作将继续执行。"
            self.update_buttons()

    def submit_job(self, job):
        if not isfinite(job.duration) or not 1 <= job.duration <= 8:
            return False
        if job.connection_epoch != self.epoch or not self.can_submit_motion():
            return False
        self.moving = True
        self.active_job = job
        self.revision += 1
        label = job.prepare.title if job.prepare else ACTIONS[job.action]
        self.action_status.content = f"已下发到执行队列 · {label}"
        self.jobs.put(job)
        self.update_buttons()
        return True

    def toggle_connection(self, event):
        if event.client_id is not None and not self.args.offline and not getattr(self.args, "reach", False):
            with self.lock:
                self.set_connection(bool(event.target.value))

    def disconnect_if_unused(self, _client):
        with self.lock:
            if not self.stop.is_set() and self.want_connection and not self.server.get_clients():
                self.connection.value = False
                self.set_connection(False)

    def set_connection(self, connected):
        if not connected and self.active_job is not None:
            self.active_job.cancelled.set()
            try:
                self.jobs.get_nowait()
            except Empty:
                pass  # The SDK worker owns the in-flight job.
            else:
                self.active_job = None
                self.moving = False
        self.want_connection = connected
        self.epoch += 1
        self.live = None
        self.live_tcp = None
        self.live_root.visible = False
        self.live_status.content = ""
        self.connection_status.content = "正在连接 SDK…" if connected else "SDK 已断开"
        self.update_buttons()

    def render(self, model, pose: Pose):
        joints = dict(zip(PROTOCOL_JOINT_NAMES, pose.q, strict=True))
        for side, opening in zip(("L", "R"), pose.claws or (0.0, 0.0), strict=True):
            # The URDF's drive travel models opening, while the numeric feedback stays in OEM percent.
            joints[f"grasper_{side}_drive_Joint"] = drive_from_opening(opening / 100)
        model.update_cfg(np.array([joints.get(name, 0.0) for name in model.get_actuated_joint_names()]))

    def set_ghost(self, pose: Pose, *, from_ik=None):
        self.ghost = pose
        if from_ik is None:
            self.revision += 1
            self.ik_request = None
            self.pending_ik = False
            self.ik_status.content = "已回填蓝色目标 · 编辑后点击求解"
        with self.server.atomic():
            self.render(self.preview, pose)
            for slider, value in zip(self.joints, np.rad2deg(pose.q), strict=True):
                slider.value = round(float(value), 2)
            for slider, value in zip(self.claws, pose.claws, strict=True):
                slider.value = round(value)
            for side in SIDES:
                self.sync_tcp(side, move_handle=side != from_ik)
            if from_ik is None:
                self.fill_input()
            self.update_buttons()

    def add_execution(self, gui, action):
        button = gui.add_button(ACTIONS[action], icon=Icon.PLAYER_PLAY, color="orange", disabled=True)
        self.action_buttons[action] = button

        @button.on_click
        def confirm_action(event):
            self.confirm(event, action)

    @property
    def side(self):
        return SIDES[self.arm.options.index(self.arm.value)]

    @property
    def offset(self):
        if self.reference.value == "自定义前移":
            return self.custom_offset.value
        return REFERENCE[self.reference.value]

    def sync_tcp(self, side, *, move_handle=True):
        xyz, wxyz = self.ik.pose(side, self.ghost.q)
        frame = self.target_frames[side]
        frame.position, frame.wxyz = xyz, wxyz
        self.target_labels[side].position = xyz + [0, 0.055 if side == "left" else -0.055, 0.018]
        selected = side == self.side
        handle = self.gizmos[side]
        handle.visible = selected and self.drag.value
        grasp = self.grasp_frames[side]
        grasp.visible = selected and bool(self.offset)
        if selected:
            point, rotation = reference_pose(xyz, wxyz, self.offset)
            quat = rotation.as_quat(scalar_first=True)
            if move_handle:
                handle.position, handle.wxyz = point, quat
            if self.offset:
                grasp.position, grasp.wxyz = point, quat
            self.readout.content = (
                f'<div class="pose-read">{SIDE_LABELS[side]}臂 · 蓝色 TCP　XYZ (m)<br>'
                f"<b>{vector_text(xyz, 5)}</b></div>"
            )

    def fill_input(self):
        xyz, wxyz = self.ik.pose(self.side, self.ghost.q)
        point, rotation = reference_pose(xyz, wxyz, self.offset)
        self.position.value = vector_text(point)
        self.orientation.label = "P Y R (°)" if self.offset else "W X Y Z"
        self.orientation.value = orientation_text(rotation, self.offset)
        hint = (
            "工具 · Pitch, Yaw, Roll (°) · 橙点沿 SDK −Z 前移"
            if self.offset
            else "SDK · 单位四元数，W 在前 · 可粘贴逗号分隔的数值"
        )
        self.convention.content = f'<div class="pose-meta">{hint}</div>'

    def copy_live(self, _event):
        with self.lock:
            if self.live is not None:
                claws = self.live.claws if self.live.claws is not None else self.ghost.claws
                self.pristine = False
                self.set_ghost(Pose(self.live.q, claws))
                if self.live.claws is None:
                    self.action_status.content = "已对齐 16 轴。夹爪反馈暂不可用，保留原虚影开度。"

    def edit_ghost(self, event, index, *, claw):
        if event.client_id is None:
            return
        with self.lock:
            self.pristine = False
            q = list(self.ghost.q)
            claws = tuple(slider.value for slider in self.claws)
            if not claw:
                q[index] = float(np.deg2rad(event.target.value))
            self.set_ghost(Pose.read(q, claws))

    async def toggle_drag(self, event):
        if event.client_id is not None:
            with self.lock:
                self.sync_tcp(self.side)

    async def change_reference(self, event):
        if hasattr(self, "custom_offset"):
            self.custom_offset.visible = self.reference.value == "自定义前移"
        if event.client_id is not None:
            self.reset_input(event)

    def reset_input(self, _event):
        with self.lock:
            self.set_ghost(self.ghost)

    async def edit_input(self, event):
        if event.client_id is not None:
            with self.lock:
                self.invalidate_ik("输入已更改 · 请重新求解")

    def invalidate_ik(self, message):
        self.pristine = False
        self.revision += 1
        self.ik_request = None
        self.pending_ik = True
        self.ik_status.content = message
        self.update_buttons()

    async def solve_input(self, _event):
        with self.lock:
            self.invalidate_ik("正在求解…")
            try:
                xyz, wxyz = parse_target(self.position.value, self.orientation.value, self.offset)
            except ValueError as error:
                self.ik_status.content = f"**输入有误** · {error}"
                return
            self.ik_request = (self.side, xyz, wxyz, "manual", self.revision, self.offset)
            self.ik_wake.set()

    def request_ik(self, event, side):
        with self.lock:
            if side != self.side or not event.target.visible:
                return
            self.invalidate_ik("拖拽预览中…")
            if event.phase == "start":
                return
            rotation = Rotation.from_quat(event.target.wxyz, scalar_first=True)
            xyz, wxyz = sdk_pose(event.target.position.copy(), rotation, self.offset)
            self.ik_request = (side, xyz, wxyz, event.phase, self.revision, self.offset)
            self.ik_wake.set()

    def ik_loop(self):
        while not self.stop.is_set():
            self.ik_wake.wait()
            with self.lock:
                self.ik_wake.clear()
                if self.ik_request is None or self.stop.is_set():
                    continue
                side, xyz, wxyz, phase, revision, offset = self.ik_request
                self.ik_request = None
                seed = self.ghost
            try:
                q = self.ik.solve(side, xyz, wxyz, seed.q)
                pose = Pose.read((*q, *seed.q[14:]), seed.claws)
                predicted = self.ik.pose(side, pose.q)
                achieved, rot = reference_pose(*predicted, offset)
                requested, goal = reference_pose(xyz, wxyz, offset)
                distance = np.linalg.norm(achieved - requested) * 1000
                angle = np.rad2deg((rot.inv() * goal).magnitude())
                message = f"**{SIDE_LABELS[side]}臂已解** · 误差 {distance:.2f} mm / {angle:.2f}°"
            except IKUnreachable as error:
                pose = None
                message = (
                    f"**无解** · TCP 误差 {error.position_error_m * 1000:.2f} mm / "
                    f"{error.rotation_error_deg:.2f}° · 保留原预览"
                )
            except Exception as error:
                pose = None
                message = f"**求解失败** · {error}"
            with self.lock:
                if revision != self.revision or side != self.side or offset != self.offset:
                    continue
                final = phase in ("manual", "end")
                if pose is not None:
                    self.pending_ik = not final
                    self.set_ghost(pose, from_ik=side)
                    if phase != "manual":
                        self.fill_input()
                if final:
                    self.sync_tcp(side)
                self.ik_status.content = message

    def prepare_poses(self, path) -> tuple[Pose, ...]:
        held = self.live or self.ghost
        return tuple(Pose((*arms, *held.q[14:]), held.claws or self.ghost.claws) for arms in path.arms[1:])

    def selected_poses(self) -> tuple[Pose, ...]:
        name = self.selected.value
        path = PREPARE_PATHS.get(name)
        return self.prepare_poses(path) if path else self.presets[name]

    def update_steps(self):
        with self.lock:
            path = PREPARE_PATHS.get(self.selected.value)
            labels = path.labels if path else ("",) * len(self.selected_poses())
            options = [f"{index} · {label}" if label else str(index) for index, label in enumerate(labels, 1)]
            self.step.options = options
            self.step.value = options[0]
            self.preset_status.content = (
                f"{path.description} 这里预览参考路径，实际下发时按实时关节和 TCP 选择步骤。"
                "头部与夹爪保持原位。"
                if path
                else f"{len(labels)} 段 · 逐段预览后再确认下发"
            )

    def preview_step(self, _event):
        with self.lock:
            index = self.step.options.index(self.step.value)
            self.pristine = False
            self.set_ghost(self.selected_poses()[index])
            self.action_status.content = f"已载入 **{self.selected.value}** 第 {index + 1} 段到虚影"

    def source_pose(self):
        if self.source.value == "虚影":
            return self.ghost
        if self.live is None or self.live.claws is None:
            raise ValueError("保存真机需要当前 16 轴和双夹爪均有 SDK 反馈。")
        return self.live

    def save(self, poses):
        name = self.name.value.strip()
        if not name or name in PREPARE_PATHS:
            raise ValueError("请填写与内置 Prepare 路径不同的预设名称。")
        updated = {**self.presets, name: tuple(poses)}
        write_presets(self.args.preset_file, self.args.robot_id, updated)
        self.presets = updated
        self.selected.options = [*PREPARE_PATHS, *self.presets]
        self.selected.value = name
        self.update_steps()
        self.action_status.content = f"已保存 **{name}** · {len(poses)} 段"

    def save_single(self, _event):
        with self.lock:
            try:
                self.save([self.source_pose()])
            except (OSError, ValueError) as error:
                self.action_status.content = f"保存失败 · {error}"

    def add_step(self, _event):
        with self.lock:
            try:
                self.draft.append(self.source_pose())
                self.draft_status.content = f"待保存路径 · {len(self.draft)} 段"
            except ValueError as error:
                self.action_status.content = str(error)

    def save_path(self, _event):
        with self.lock:
            try:
                if len(self.draft) < 2:
                    raise ValueError("请至少添加两段姿态。")
                self.save(self.draft)
                self.clear_draft()
            except (OSError, ValueError) as error:
                self.action_status.content = f"保存失败 · {error}"

    def clear_draft(self, _event=None):
        with self.lock:
            self.draft.clear()
            self.draft_status.content = "待保存路径 · 0 段"

    def preflight(self, job, actual, tcp):
        """Check the complete proposed MoveJ path outside the UI lock. Recheck in the worker."""
        if job.prepare:
            path = job.prepare
            if path.needs_tcp(actual.q[:14]) and tcp is None:
                raise JobStopped("缺少 SDK TCP 反馈")
            moves = path.plan(actual.q[:14], tcp)
            if not moves:
                raise JobStopped("已经到位")
            targets = []
            q = list(actual.q)
            for move in moves:
                q[move.axes] = move.goal[move.axes]
                targets.append(Pose(tuple(q), actual.claws))
        elif job.action in SIDES:
            q = list(actual.q)
            axes = ARM_AXES[job.action]
            q[axes] = job.poses[0].q[axes]
            targets = [Pose(tuple(q), actual.claws)]
        elif job.action in ("arms", "all", "path"):
            targets = job.poses
        else:
            return job.poses
        for target in targets:
            self.check_interpolation(actual, target.q[:14])
            actual = Pose((*target.q[:14], *actual.q[14:]), actual.claws)
        return targets

    def confirm(self, event, action, *, prepare_name=None):
        with self.lock:
            if event.client is None or not self.can_submit_motion():
                return
            if action in (*SIDES, "arms", "all") and self.pending_ik:
                return
            if action in SIDES and action != self.side:
                return
            revision = self.revision
            selection = (prepare_name or self.selected.value) if action == "path" else None
            prepare = PREPARE_PATHS.get(selection)
            if prepare and prepare.stage(self.live.q[:14]) == len(prepare.labels):
                self.action_status.content = "已在停车位" if prepare.key == PARK else "已到待命位"
                return
            if action == "path":
                poses = self.prepare_poses(prepare) if prepare else self.selected_poses()
            elif action in {"claws", "all"}:
                poses = (Pose.read(self.ghost.q, [slider.value for slider in self.claws]),)
            else:
                poses = (self.ghost,)
            job = Job(action, poses, float(self.duration.value), self.epoch, prepare)
            label = prepare.title if prepare else (selection or "当前虚影")
            measured = self.live
            feedback_tcp = self.live_tcp
            confirmed_start = measured.q
            confirmed_duration = self.duration.value
        try:
            preview = self.preflight(job, measured, feedback_tcp)
        except (JobStopped, ValueError) as error:
            self.action_status.content = f"预检未通过 · {error}"
            return
        with self.lock:
            if (
                not self.can_submit_motion()
                or self.revision != revision
                or self.epoch != job.connection_epoch
            ):
                return
        expires = monotonic() + 45
        modal = event.client.gui.add_modal(f"确认真机运动 · {self.args.robot_id}")
        timing = "根据实时反馈选择路线" if prepare else f"每段 {job.duration:.1f} 秒"
        if action == "claws":
            timing = "原厂夹爪速度"
        lines = []
        for pose in preview:
            angles = np.rad2deg(pose.q)
            arms = " / ".join(
                ", ".join(f"{x:.1f}" for x in angles[axis]) for axis in (slice(0, 7), slice(7, 14))
            )
            head = ", ".join(f"{x:.1f}" for x in angles[14:])
            claws = ", ".join(f"{x:.0f}%" for x in (pose.claws or ()))
            details = []
            if action in SIDES:
                xyz, _ = self.ik.pose(action, pose.q)
                details.append(f"{SIDE_LABELS[action]}臂 SDK TCP (m) {vector_text(xyz, 5)}")
                details.append("关节 (°) " + vector_text(angles[ARM_AXES[action]], 2))
                details.append("另一臂、头部和夹爪保持不动")
            if action in {"arms", "path", "all"}:
                details.append(f"双臂 {arms}°")
            if action in {"head", "all"}:
                details.append(f"头 {head}°")
            if action in {"claws", "all"}:
                details.append(f"夹爪 {claws}")
            lines.append(" · ".join(details))
        with modal:
            event.client.gui.add_markdown(
                f"**{ACTIONS[action]}** · {label} · {timing}\n\n"
                + "\n".join(f"{index}. {line}" for index, line in enumerate(lines, 1))
            )
            event.client.gui.add_markdown(
                "请确认设备编号与全程净空。关节插值自碰撞检查不含桌面、人员或环境。"
            )
            apply = event.client.gui.add_button("确认下发", color="red")
            cancel = event.client.gui.add_button("取消")
        cancel.on_click(lambda _: modal.close())

        @apply.on_click
        def submit(_):
            with self.lock:
                if (
                    self.live is None
                    or monotonic() > expires
                    or not near(self.live.q, confirmed_start)
                    or revision != self.revision
                    or (action != "path" and job.poses[0].q != self.ghost.q)
                    or self.duration.value != confirmed_duration
                    or (action == "path" and prepare_name is None and selection != self.selected.value)
                    or (action == "path" and prepare is None and poses != self.selected_poses())
                ):
                    self.action_status.content = "设备、目标或确认状态已更改，请重新确认。"
                elif not self.submit_job(job):
                    self.action_status.content = "SDK 连接已变化或正在执行，请重新确认。"
            modal.close()

    def request_camera(self, _event):
        with self.lock:
            if self.args.offline or self.camera_config is None or self.camera.disabled:
                return
            self.camera.disabled = True
            self.camera_image.visible = False
            self.camera_status.content = "正在读取头相机…"
            self.camera_worker = Thread(target=self.capture_head, name="head-camera", daemon=True)
            self.camera_worker.start()

    def capture_head(self):
        try:
            import cv2

            from .camera import capture
            from .projection import head_projection

            frame, sample = capture(self.args.camera_host, self.camera_config)
            if not self.stop.is_set():
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    if sample["frame_id"] != self.calibration.cameras["head"].frame_id:
                        raise ValueError("相机光学坐标系与标定不符")
                    rgb, status = head_projection(self.calibration, rgb, sample["joints"])
                except (ValueError, KeyError, ImportError, cv2.error) as error:
                    status = f"原图 · 未投影 TCP · {error}"
                self.camera_image.image = rgb
                self.camera_image.visible = True
                self.camera_status.content = status
        except TimeoutError as error:
            if not self.stop.is_set():
                self.camera_status.content = f"头相机超时\n\n```\n{error}\n```"
        except Exception as error:
            if not self.stop.is_set():
                self.camera_status.content = show_error(error)
        finally:
            if not self.stop.is_set():
                self.camera.disabled = False

    def show_live(self, pose, epoch, tcp, claw_error, *, gripper_only=False):
        with self.lock:
            if not self.want_connection or epoch != self.epoch:
                return
            self.live = pose
            self.live_tcp = tcp
            if not gripper_only:
                self.samples += 1
                label = "SDK 已连接 · 只读" if self.args.read_only else "SDK 已连接"
                self.connection_status.content = f"{label} · 16 轴已同步"
            angles = np.rad2deg(pose.q)
            lines = [
                f"左臂 {' / '.join(f'{x:.1f}' for x in angles[:7])}°",
                f"右臂 {' / '.join(f'{x:.1f}' for x in angles[7:14])}°",
                f"头俯仰 {angles[14]:.1f}° · 偏航 {angles[15]:.1f}°",
            ]
            if pose.claws is not None:
                lines.append(f"夹爪 左 {pose.claws[0]:.1f}% · 右 {pose.claws[1]:.1f}%")
            if tcp is not None:
                lines += [
                    f"{label} SDK TCP ({', '.join(f'{x:.3f}' for x in xyz)}) m"
                    for label, xyz in (("左", tcp.left_pos), ("右", tcp.right_pos))
                ]
            if claw_error:
                lines.append(show_error(claw_error))
            with self.server.atomic():
                self.live_status.content = "  \n".join(lines)
                self.render(self.solid, pose)
                for side, frame in self.live_frames.items():
                    frame.visible = tcp is not None
                    if tcp is not None:
                        frame.position = getattr(tcp, f"{side}_pos")
                        frame.wxyz = getattr(tcp, f"{side}_quat")
                if self.pristine:
                    self.copy_live(None)
                self.live_root.visible = True
                self.update_buttons()

    def robot_loop(self):
        client = None
        client_epoch = -1
        claws = tcp = claw_error = None
        slow_poll_at = 0.0

        def sample():
            nonlocal slow_poll_at, claws, tcp, claw_error
            q = client.get_joint_state()
            if monotonic() >= slow_poll_at:
                slow_poll_at = monotonic() + 1.0
                try:
                    feedback = client.get_gripper_state()
                    claws = (feedback["left_opening"], feedback["right_opening"])
                    claw_error = None
                except Exception as error:
                    claws, claw_error = None, error
                try:
                    tcp = client.get_move_pose()
                except Exception as error:
                    tcp = None
                    print(f"SDK TCP feedback: {error}", file=sys.stderr, flush=True)
            pose = Pose.read(q, claws)
            self.show_live(pose, client_epoch, tcp, claw_error)
            return pose

        def publish_claws(feedback):
            nonlocal claws, claw_error, slow_poll_at
            openings = tuple(feedback.get(f"{side}_opening") for side in SIDES)
            if not all(map(valid_claw_opening, openings)):
                return
            slow_poll_at = monotonic() + 1.0
            if openings == claws and claw_error is None:
                return
            claws, claw_error = openings, None
            with self.lock:
                if self.live is not None:
                    self.show_live(Pose.read(self.live.q, claws), client_epoch, tcp, None, gripper_only=True)

        try:
            while not self.stop.is_set():
                tick = monotonic()
                with self.lock:
                    want = self.want_connection
                    epoch = self.epoch
                if client is not None and (not want or client_epoch != epoch):
                    client.close()
                    client = None
                if want:
                    try:
                        if client is None:
                            slow_poll_at = 0.0
                            client_type = ReadOnlyClient if self.args.read_only else Tron2OfficialClient
                            client = client_type(
                                host=self.args.robot_host,
                                port=self.args.robot_port,
                                accid=self.args.robot_id,
                                timeout_sec=2.0,
                            )
                            client_epoch = epoch
                            client.connect()
                        pose = sample()
                        try:
                            job = self.jobs.get_nowait()
                        except Empty:
                            job = None
                        if job is not None:
                            try:
                                self.check_job(job)
                                result = self.run_job(client, job, pose, sample, publish_claws)
                                self.action_status.content = result or "已完成 · SDK 实测到位"
                            except (Tron2MotionRejection, JobStopped) as error:
                                self.action_status.content = show_error(error)
                            except Exception as error:
                                self.action_status.content = show_error(error)
                                raise
                            finally:
                                with self.lock:
                                    self.active_job = None
                                    self.moving = False
                                    self.update_buttons()
                    except Exception as error:
                        if client is not None:
                            client.close()
                            client = None
                        with self.lock:
                            if self.epoch == epoch:
                                self.want_connection = False
                                self.epoch += 1
                                self.live = None
                                self.live_tcp = None
                                self.active_job = None
                                self.moving = False
                                self.live_root.visible = False
                                self.connection.value = False
                                self.live_status.content = ""
                                self.connection_status.content = show_error(error)
                                self.update_buttons()
                self.stop.wait(max(0.0, 0.2 - (monotonic() - tick)))
        finally:
            if client is not None:
                client.close()

    def check_job(self, job, *, in_flight=False):
        if (
            self.stop.is_set()
            or self.args.read_only
            or self.args.offline
            or not self.want_connection
            or job.connection_epoch != self.epoch
            or (job.cancelled.is_set() and not in_flight)
        ):
            raise JobStopped("已取消后续下发。已接收的运动由控制器继续执行。")

    def run_job(self, client, job, actual, sample, publish_claws):
        if job.action in ("head", "all"):
            # Preflight before the first arm segment of a combined job.
            client.head_command(job.poses[-1].q[14:])
        if job.prepare is not None:
            path = job.prepare
            self.check_job(job)
            actual = sample()
            q14 = actual.q[:14]
            tcp = client.get_move_pose() if path.needs_tcp(q14) else None
            moves = path.plan(q14, tcp)
            last_goal = None
            for index, move in enumerate(moves, 1):
                if last_goal is not None:
                    actual = sample()
                    if not near(np.asarray(actual.q[:14]), last_goal):
                        raise JobStopped(f"{path.title} · 双臂反馈已离开上一个到达的阶段。")
                q = list(actual.q[:14])
                q[move.axes] = move.goal[move.axes]
                last_goal = tuple(q)
                self.action_status.content = f"{path.title} · MoveJ 第 {index}/{len(moves)} 段 · {move.label}"
                self.check_interpolation(actual, last_goal)
                self.move_axes(client, job, "arms", last_goal, move.duration, sample)
            return "已到开机停车位" if path.key == PARK else f"{path.title} · 已到待命位"
        if job.action in SIDES:
            self.check_job(job)
            actual = sample()
            axes = ARM_AXES[job.action]
            target = list(actual.q[:14])
            target[axes] = job.poses[0].q[axes]
            self.action_status.content = f"{SIDE_LABELS[job.action]}臂 MoveJ · 检查自碰撞"
            self.check_interpolation(actual, target)
            self.action_status.content = f"{SIDE_LABELS[job.action]}臂 MoveJ · 执行中"
            self.move_axes(client, job, "arms", tuple(target), job.duration, sample)
            return
        if job.action in {"arms", "path", "all"}:
            for index, target in enumerate(job.poses, 1):
                self.action_status.content = f"MoveJ · 第 {index} / {len(job.poses)} 段"
                self.check_interpolation(sample(), target.q[:14])
                self.move_axes(client, job, "arms", target.q[:14], job.duration, sample)
        target = job.poses[-1]
        if job.action in {"head", "all"}:
            self.action_status.content = "MoveH · 执行中"
            self.move_axes(client, job, "head", target.q[14:], job.duration, sample)
        if job.action in {"claws", "all"}:
            return self.move_claws(
                client, job, tuple(round(opening) for opening in target.claws), publish_claws
            )

    def check_interpolation(self, actual, target):
        if actual.claws is None:
            raise JobStopped("缺少夹爪反馈，无法检查 MoveJ 自碰撞。")
        try:
            self.ik.check_move_j(actual.q, target, tuple(v / 100 for v in actual.claws))
        except (ValueError, RuntimeError) as error:
            raise JobStopped(f"MoveJ 未下发 · {error}") from error

    def move_claws(self, client, job, goals, publish_claws):
        if len(goals) != 2 or not all(map(valid_claw_opening, goals)):
            raise JobStopped("夹爪目标必须在 0–100% 范围内。")
        trackers = {side: ClawReadback(goal) for side, goal in zip(SIDES, goals, strict=True)}
        self.action_status.content = f"双夹爪 · 左请求 {goals[0]}% · 右请求 {goals[1]}%"
        self.check_job(job)
        last_stamp = None
        try:
            last_stamp, feedback = read_claws(client, CLAW_READ_TIMEOUT_S)
        except Exception as error:
            for tracker in trackers.values():
                tracker.error = error
        else:
            for side, tracker in trackers.items():
                opening = feedback.get(f"{side}_opening")
                if valid_claw_opening(opening):
                    tracker.initial = float(opening)

        self.check_job(job)
        client.set_grippers(*goals)

        deadline = monotonic() + CLAW_WAIT_S
        while (remaining := deadline - monotonic()) > 0:
            self.check_job(job, in_flight=True)
            try:
                stamp, feedback = read_claws(client, min(remaining, CLAW_READ_TIMEOUT_S))
            except Exception as error:
                for tracker in trackers.values():
                    if tracker.status is None:
                        tracker.error = error
                    tracker.steady_since = None
            else:
                self.check_job(job, in_flight=True)
                now = monotonic()
                if last_stamp is not None and stamp <= last_stamp:
                    for tracker in trackers.values():
                        tracker.steady_since = None
                else:
                    last_stamp = stamp
                    publish_claws(feedback)
                    for side, tracker in trackers.items():
                        opening = feedback.get(f"{side}_opening")
                        if valid_claw_opening(opening):
                            tracker.observe(float(opening), now)
                        else:
                            tracker.status = tracker.steady_since = None
                            tracker.error = RuntimeError(f"Invalid SDK {side} gripper opening: {opening!r}")
                    if all(tracker.status is not None for tracker in trackers.values()):
                        break
            if (remaining := deadline - monotonic()) > 0:
                self.stop.wait(min(CLAW_POLL_S, remaining))

        return "  \n".join(tracker.summary(side) for side, tracker in trackers.items())

    def move_axes(self, client, job, section, q, duration, sample):
        axis = slice(0, 14) if section == "arms" else slice(14, 16)
        values = np.asarray(q, dtype=float)
        limits = (
            np.concatenate([np.array(_OEM_BOUNDS_RAD[s]).T for s in SIDES])
            if section == "arms"
            else np.array(HEAD_BOUNDS)
        )
        if (
            values.shape != (len(limits),)
            or not np.all(np.isfinite(values))
            or np.any(values < limits[:, 0])
            or np.any(values > limits[:, 1])
            or not isfinite(duration)
            or not 1 <= duration <= 8
        ):
            raise JobStopped("目标超出关节限位或时长范围。")
        sdk_call = client.move_j if section == "arms" else client.move_h
        self.check_job(job)
        started = monotonic()
        sdk_call(q, duration_sec=duration)
        settled_at = started + duration
        while True:
            self.check_job(job, in_flight=True)
            actual = sample()
            now = monotonic()
            measured = np.asarray(actual.q[axis])
            if now >= settled_at and near(measured, q):
                self.check_job(job)
                return
            if now >= settled_at + 2.0:
                error_deg = np.rad2deg(np.max(np.abs(measured - q)))
                raise JobStopped(f"实测最大关节误差 {error_deg:.2f}°。已停止后续下发。")
            self.stop.wait(0.2)


class JobStopped(RuntimeError):
    """An explicit job ended before reaching its remaining stages."""


def show_error(error):
    message = (
        error.response.get("message", str(error)) if isinstance(error, Tron2MotionRejection) else str(error)
    )
    return f"**停止或读取失败**\n\n```\n{message}\n```"
