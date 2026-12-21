"""Offline Viser workspace. The teach draft, planning snapshot and playback are separate."""

import warnings
from dataclasses import replace
from html import escape
from threading import Thread
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ..presets import Pose
from .batch import Batch, grid, report, summary, worker_pool
from .feedback import read_snapshot
from .planning import BUDGETS, at_time, evaluate, playback
from .view import COLORS, VIEWS, View, camera_view, category
from .world import SLICES, Scene, Task

STATUS = {
    "bound": "超出臂展",
    "no_ik": "本轮未找到 IK",
    "endpoint_collision": "终点碰撞",
    "invalid_start": "起点冲突",
    "preview": "终点无碰撞",
    "ok": "已验证路径",
    "review_failed": "复核未通过",
    "timeout": "超时 · 路径未知",
}
LAYERS = ("A · 满足关节限位", "B · 终点无碰撞", "C · 找到无碰路径")
TOOLS = {"前移 42 mm": 42.0, "前移 30 mm": 30.0, "SDK TCP": 0.0, "自定义": None}


def note(text, color="#276085"):
    return f'<div style="margin:4px 10px 8px;font-size:12px;line-height:1.7;color:{color}">{text}</div>'


class ReachPanel:
    def __init__(self, studio, urdf):
        self.s = studio
        self.lock = studio.lock
        self.folder = studio.args.reach_cache
        self.base = Scene.load(studio.args.collision_xml, studio.calibration)
        self.record = studio.args.record
        self.last_end = None
        self.reading = False
        self.snapshot = self.from_pose(self.record.pose) if self.record else self.base
        self.view = View(studio.server, self.base, urdf, bool(studio.args.bundle))
        self.pool = worker_pool(1)
        self.revision = 0
        self.pending = self.current = self.result = self.motion = None
        self.playing = False
        self.active = None
        self.rows = {}
        self.map_key = None
        self.last_draw = 0
        self.dirty = False
        self.build(studio.server.gui)
        studio.workspace.on_update(self.switch)
        self.switch(None)
        self.thread = Thread(target=self.tick, daemon=True, name="reach-display")
        self.thread.start()

    def build(self, g):
        badge = "离线仿真" if self.s.args.offline else "只读快照 · 仿真"
        self.group = g.add_folder(None)
        with self.group:
            g.add_html(
                '<style>.mantine-Button-root{border-radius:6px}.mantine-Slider-markLabel{font-size:10px!important}.mantine-NumberInput-input{font-variant-numeric:tabular-nums}</style><div style="background:#132f47;color:#e5f8ff;margin:2px 10px 8px;padding:11px 12px;border-radius:9px;font-size:12px"><b style="color:#6ce2c4">● '
                + badge
                + "</b>　实心起点 · 蓝色目标</div>"
            )
            g.add_button_group("视角", tuple(VIEWS)).on_click(
                lambda e: camera_view(e.client.camera, e.target.value)
            )
            self.arm = g.add_dropdown("操作臂", ("左臂", "右臂"))
            self.limit = g.add_dropdown(
                "当前限位",
                ("实验组", "原厂 ±43°"),
                initial_value="原厂 ±43°" if self.record or not self.s.args.offline else "实验组",
            )
            self.j7 = g.add_slider("实验 J7 ±°", 0, 180, 1, 87)
            self.start = g.add_dropdown(
                "规划起点", self.sources(), initial_value=self.record_label if self.record else "Prepare"
            )
            self.record_note = g.add_html("")
            self.read_button = g.add_button("只读获取当前姿态", visible=not self.s.args.offline, color="gray")
            self.read_button.on_click(self.acquire)
            self.read_note = g.add_html("")
            self.refresh = g.add_button("重新读取示教虚影", visible=False, color="gray")
            self.refresh.on_click(self.capture)
            self.status = g.add_html("")
            self.plan = g.add_button("从起点规划")
            self.plan.on_click(lambda _: self.request(True))
            self.retry = g.add_button("追加 30 秒搜索", visible=False)
            self.retry.on_click(lambda _: self.request(True, extra=True))
            self.player = g.add_folder(None, visible=False)
            with self.player:
                self.choice = g.add_dropdown("候选轨迹", ("1",))
                self.choice.on_update(self.select_path)
                self.metric = g.add_html("")
                g.add_button_group("仿真", ("播放", "暂停", "重播")).on_click(self.play)
                self.time = g.add_slider("进度 %", 0.0, 100.0, 0.1, 0.0)
                self.time.on_update(self.seek)
                self.speed = g.add_dropdown("播放速度", ("1×", "0.5×", "0.25×"))
                self.tree = g.add_checkbox("显示 RRT 搜索树", False)
                self.tree.on_update(self.visibility)
                g.add_button("以此终点规划下一段", color="gray").on_click(self.continue_from_goal)
            self.target = g.add_folder("目标夹爪 · cm / °")
            with self.target:
                self.coords = [
                    g.add_slider(label, float(lo), float(hi), 0.1, float(val))
                    for label, lo, hi, val in (
                        ("X 前伸", 0, 100, 27 if self.record else 40),
                        ("Y 向左", -100, 100, 32 if self.record else 10),
                        ("Z 离桌", 0, 50, 3.5),
                        ("俯仰 P", -180, 180, 45),
                        ("偏航 Y", -180, 180, 0),
                        ("横滚 R", -180, 180, 0),
                    )
                ]
                self.tool = g.add_dropdown("抓取点", tuple(TOOLS))
                self.mm = g.add_number("前移 mm", 42.0, step=0.1, visible=False)
                self.drag = g.add_checkbox("拖动目标", True)
                self.drag.on_update(self.visibility)
                g.add_button_group("Fast-RUA", ("45° 正向", "45° 反向", "垂直向下")).on_click(self.preset)
                with g.add_folder("示例与关节解", expand_by_default=False):
                    g.add_button_group("示例", ("直连", "绕行")).on_click(self.example)
                    self.ik = g.add_slider("预览解", 1, 2, 1, 1, visible=False)
                    self.ik.on_update(self.select_ik)
                    self.details = g.add_html("")
            self.maps = g.add_folder("工作空间扫描")
            with self.maps:
                self.volume = g.add_dropdown("采样", ("XY 平面", "XYZ 空间 · 10 cm"))
                self.step = g.add_dropdown("间距", ("5 cm", "10 cm", "2 cm", "1 cm"))
                self.compare = g.add_dropdown("对比", ("原厂 / 实验", "左臂 / 右臂"))
                self.go = g.add_button("开始扫描")
                self.go.on_click(self.scan)
                self.controls = g.add_button_group("任务", ("暂停", "继续", "取消"), visible=False)
                self.controls.on_click(self.control)
                self.progress = g.add_html("")
                self.output = g.add_folder(None, visible=False)
                with self.output:
                    self.layer = g.add_dropdown("显示", LAYERS, initial_value=LAYERS[1])
                    self.legend = g.add_html("")
                    self.show_all = g.add_checkbox("显示未找到解的点", False)
                    self.stats = g.add_html("")
                    g.add_button_group("导出", ("JSON", "Markdown")).on_click(self.export)
            with g.add_folder("显示与采样", expand_by_default=False):
                self.solid = g.add_checkbox("显示实心起点", True)
                self.table = g.add_checkbox("显示桌面", True)
                self.power = g.add_dropdown("IK 种子", ("快速 · 1.6 万", "密集 · 52 万"))
                g.add_html(
                    note(
                        "X 向前，Y 向左，Z 为离桌高度。工具 X 沿 SDK −Z。<br>拖动旋转 · 右键平移 · 滚轮缩放 · WASD 移动<br>桌沿 X 24.6 cm · 桌高 −48 cm · 无额外余量"
                    )
                )
        for h in (self.solid, self.table):
            h.on_update(self.visibility)
        for h in (self.layer, self.show_all):
            h.on_update(self.redraw)
        for h in (
            *self.coords,
            self.arm,
            self.j7,
            self.limit,
            self.start,
            self.mm,
            self.tool,
            self.power,
            self.volume,
            self.step,
            self.compare,
        ):
            h.on_update(self.edit)
        self.view.control.on_update(self.dragged)

    @property
    def teach(self):
        return self.s.workspace.value.startswith("Teach")

    @property
    def cm(self):
        return tuple(float(h.value) for h in self.coords[:3])

    @property
    def task(self):
        offset = TOOLS[self.tool.value]
        return Task(
            self.snapshot,
            "left" if self.arm.value == "左臂" else "right",
            float(self.j7.value),
            tuple(float(h.value) for h in self.coords[3:]),
            float(self.mm.value) if offset is None else offset,
            14 if self.power.value.startswith("快速") else 19,
        )

    @property
    def group_index(self):
        return 1 if self.limit.value == "实验组" else 0

    def switch(self, event):
        from ..studio import OFFLINE_POSE

        with self.lock:
            s = self.s
            teach = self.teach
            self.group.visible = self.view.root.visible = not teach
            s.teach_group.visible = s.teach_panel.visible = teach
            s.drag.value = False
            s.revision += 1
            s.ik_request = None
            for h in (*s.target_frames.values(), *s.target_labels.values()):
                h.visible = teach
            for h in (*s.gizmos.values(), *s.grasp_frames.values()):
                h.visible = False
            if teach:
                self.reset()
                self.view.highlight(s.preview, None)
                s.live_root.visible = s.ghost_root.visible = True
                s.render(s.solid, OFFLINE_POSE)
                s.set_ghost(s.ghost)
            else:
                plan = s.workspace.value.startswith("Plan")
                self.maps.visible = not plan
                self.j7.visible = bool(self.group_index) or (
                    not plan and not self.compare.value.startswith("左")
                )
                self.visibility()
                if (
                    self.result is None
                    and not self.pending
                    and (self.current is None or self.current[1] != self.revision)
                ):
                    self.changed()

    def visibility(self, event=None):
        with self.lock:
            if self.teach:
                return
            self.s.live_root.visible = self.solid.value
            self.view.table.visible = self.table.value
            self.view.control.visible = self.drag.value and not self.playing
            if self.view.tree is not None:
                self.view.tree.visible = self.tree.value
            if self.view.map is not None:
                self.view.map.visible = self.maps.visible

    @property
    def record_label(self):
        return "历史实测快照" if self.s.args.offline else "只读实测快照"

    def sources(self):
        options = ["Prepare", "示教虚影快照"]
        if self.record:
            options.append(self.record_label)
        if self.last_end:
            options.append("上一段终点")
        return tuple(options)

    def from_pose(self, pose):
        return replace(self.base, start=tuple(pose.q), openings=tuple(pose.claws))

    def acquire(self, _):
        from ..studio import ReadOnlyClient

        args = self.s.args
        with self.lock:
            if args.offline or not args.read_only or self.reading or self.teach:
                return
            self.reading = self.read_button.disabled = True
            self.read_note.content = note("只读采样中…")
            rev = self.revision
        try:
            record = read_snapshot(
                ReadOnlyClient(args.robot_host, args.robot_port, args.robot_id, timeout_sec=2.0)
            )
            with self.lock:
                if self.teach or self.revision != rev or self.s.stop.is_set():
                    self.read_note.content = note("目标或工作区已变，未替换起点")
                    return
                self.record = record
                self.snapshot = self.from_pose(record.pose)
                self.start.options = self.sources()
                self.start.value = self.record_label
                self.read_note.content = ""
                self.changed()
        except Exception as exc:  # noqa: BLE001 - retain the current start on any SDK error
            self.read_note.content = note("未替换起点 · " + escape(str(exc)), "#ac4b13")
        finally:
            self.reading = self.read_button.disabled = False

    def continue_from_goal(self, _):
        with self.lock:
            if self.teach or not self.result or not self.result["C"] or self.motion is None:
                return
            q = list(self.snapshot.start)
            q[SLICES[self.task.side]] = self.motion[0][-1]
            self.last_end = self.snapshot = replace(self.snapshot, start=tuple(q))
            self.start.options = self.sources()
            self.start.value = "上一段终点"
            self.changed()

    def capture(self, _):
        with self.lock:
            if self.start.value != "示教虚影快照":
                return
            self.snapshot = self.from_pose(self.s.ghost)
            self.changed()

    def example(self, event):
        with self.lock:
            self.start.value = "Prepare"
            self.snapshot = self.base
            self.tool.value = "前移 42 mm"
            self.limit.value = "实验组"
            self.j7.value = 87
            y = 1 if self.arm.value == "左臂" else -1
            pt = (40, 10 * y, 3.5) if event.target.value == "直连" else (0, -10 * y, 10)
            for h, v in zip(self.coords, (*pt, 45, 0, 0)):
                h.value = float(v)
            self.changed()
            self.request(True)

    def preset(self, event):
        with self.lock:
            p, y = {"45° 正向": (45, 0), "45° 反向": (45, 180), "垂直向下": (90, 0)}[event.target.value]
            for h, v in zip(self.coords[3:], (p, y, 0)):
                h.value = float(v)
            self.changed()

    def edit(self, e):
        if e.client_id is None:
            return
        with self.lock:
            if e.target is self.start:
                if self.start.value == "示教虚影快照":
                    return self.capture(e)
                if self.start.value == self.record_label:
                    self.snapshot = self.from_pose(self.record.pose)
                elif self.start.value == "上一段终点":
                    self.snapshot = self.last_end
                else:
                    self.snapshot = self.base
            self.changed()

    def dragged(self, e):
        if e.client_id is None or e.phase == "start":
            return
        with self.lock:
            if self.teach:
                return
            xyz = (e.target.position - [0, 0, self.base.height]) * 100
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                y, p, r = Rotation.from_quat(e.target.wxyz, scalar_first=True).as_euler("ZYX", degrees=True)
            for h, v in zip(self.coords, (*xyz, p, y, r)):
                h.value = round(float(np.clip(v, h.min, h.max)), 1)
            self.changed(move=e.phase == "end")

    def signature(self):
        task = self.task
        arms = self.compare.value.startswith("左")
        volume = self.volume.value.startswith("XYZ")
        return (
            replace(task, side="left") if arms else task,
            arms,
            self.group_index if arms else None,
            volume,
            10 if volume else int(self.step.value.split()[0]),
            None if volume else self.cm[2],
        )

    def changed(self, move=True):
        if self.teach:
            return
        self.refresh.visible = self.start.value == "示教虚影快照"
        self.record_note.content = (
            note(escape(self.record.caption())) if self.start.value == self.record_label else ""
        )
        if self.start.value == "上一段终点":
            self.record_note.content = note("已固定上一段终点 · 调整目标后再规划")
        self.mm.visible = self.tool.value == "自定义"
        self.step.visible = self.volume.value == "XY 平面"
        self.j7.visible = bool(self.group_index) or (
            self.maps.visible and not self.compare.value.startswith("左")
        )
        if self.map_key is not None and self.map_key != self.signature():
            if self.active:
                self.active.cancel.set()
            self.map_key = None
            self.rows = {}
            self.view.clear_map()
            self.output.visible = False
            self.progress.content = note("扫描参数已变 · 重新扫描可复用相同采样点")
        t = self.task
        self.view.highlight(self.s.preview, t.side)
        self.s.render(self.s.solid, Pose(self.snapshot.start, self.snapshot.openings))
        self.view.mark.position = t.target(self.cm)
        if move:
            self.view.control.position = t.target(self.cm)
            p, y, r = t.pyr
            self.view.control.wxyz = Rotation.from_euler("ZYX", [y, p, r], degrees=True).as_quat(
                scalar_first=True
            )
        self.request(False)

    def reset(self):
        self.revision += 1
        self.playing = False
        self.result = self.pending = self.motion = None
        self.player.visible = self.ik.visible = self.retry.visible = False
        self.s.ghost_root.visible = False
        self.view.clear_path()
        self.visibility()

    def request(self, plan, extra=False):
        with self.lock:
            if self.teach:
                return
            task = self.task
            if not self.group_index:
                task = replace(task, j7=43.0)
            cached = self.result if plan else None
            if self.cm in self.rows:
                i = int(task.side == "right") if self.map_key[1] else self.group_index
                hit = self.rows[self.cm][i]
                if cached is None or hit["C"]:
                    cached = hit
            self.reset()
            self.plan.disabled = plan
            self.details.content = ""
            self.status.content = note("正在规划 · 直连受阻时尝试绕行…" if plan else "正在求解目标…")
            self.pending = (
                monotonic() + (0 if plan else 0.14),
                self.revision,
                task,
                self.cm,
                plan,
                extra,
                cached,
            )

    def tick(self):
        while not self.s.stop.wait(0.033):
            with self.lock:
                try:
                    now = monotonic()
                    if self.current and self.current[0].done():
                        job, rev, task = self.current
                        self.current = None
                        if rev == self.revision:
                            self.receive(task, job.result())
                    if self.current is None and self.pending and self.pending[0] <= now:
                        _, rev, task, cm, plan, extra, cached = self.pending
                        self.pending = None
                        future = self.pool.submit(
                            evaluate,
                            task,
                            cm,
                            single=True,
                            preview=not plan,
                            cached=cached,
                            budgets=(30.0,) if extra else BUDGETS,
                        )
                        self.current = future, rev, task
                    if self.playing:
                        t = self.t + (now - self.last_tick) * float(self.speed.value[:-1])
                        self.last_tick = now
                        self.frame(t)
                    if self.dirty and now - self.last_draw > 0.35:
                        self.draw()
                except Exception as exc:  # noqa: BLE001 - relay asynchronous worker errors to Viser
                    self.playing = self.dirty = False
                    self.plan.disabled = False
                    self.status.content = note(escape(str(exc)), "#af3b23")
                    import traceback

                    traceback.print_exc()

    def receive(self, task, result):
        self.plan.disabled = False
        self.result = result
        status = result["status"]
        detail = STATUS[status]
        if status in ("invalid_start", "endpoint_collision"):
            detail += " · " + escape(result.get("contact", ""))
        self.status.content = note(
            f"<b>{detail}</b>　IK {len(result['solutions'])} · 无碰 {len(result['free'])}",
            "#097765" if result["B"] and status in ("ok", "preview") else "#ac4b13",
        )
        self.retry.visible = status in ("timeout", "review_failed")
        self.solutions = result["free"] or result["solutions"]
        self.ik.max = max(2, len(self.solutions))
        self.ik.value = 1
        self.ik.visible = len(self.solutions) > 1 and not result["C"]
        if result["C"]:
            self.player.visible = True
            if len(result["paths"]) == 1:
                self.status.content = note(
                    "<b>已验证路径</b>　" + ("直连" if result["paths"][0]["kind"] == "C1" else "绕行"),
                    "#097765",
                )
            self.choice.options = tuple(
                f"{i + 1} · " + ("直连" if c["kind"] == "C1" else "绕行" if c["kind"] == "C2" else "原始折线")
                for i, c in enumerate(result["paths"])
            )
            self.choice.value = self.choice.options[0]
            self.choice.visible = len(self.choice.options) > 1
            self.select_path(None)
        elif self.solutions:
            self.select_ik(None)

    def render(self, q):
        full = list(self.snapshot.start)
        full[SLICES[self.task.side]] = q
        self.s.render(self.s.preview, Pose(tuple(full), self.snapshot.openings))
        self.s.ghost_root.visible = True

    def angles(self, q):
        self.details.content = note("J1 → J7　" + "　".join(f"{x:.1f}°" for x in np.rad2deg(q)))

    def select_ik(self, event):
        if event and event.client_id is None:
            return
        with self.lock:
            if self.result and self.solutions and not self.result["C"]:
                q = self.solutions[self.ik.value - 1]
                self.render(q)
                self.angles(q)

    def select_path(self, event):
        if event and event.client_id is None:
            return
        with self.lock:
            if not self.result or not self.result["C"]:
                return
            best = self.result["paths"][self.choice.options.index(self.choice.value)]
            self.playing = False
            self.motion = playback(best["path"])
            self.tree.visible = bool(self.result["tree"])
            self.view.trace(self.task, best["path"], self.result["tree"], self.tree.value)
            self.angles(best["path"][-1])
            self.metric.content = note(
                f"最大单轴 {np.rad2deg(best['peak']):.1f}° · 总行程 {np.rad2deg(best['total']):.1f}°<br>采样间隙 {best['gap'] * 1000:.1f} mm（上限 30） · {self.motion[1][-1]:.1f} s"
            )
            self.frame(self.motion[1][-1])

    def play(self, e):
        with self.lock:
            if not self.motion:
                return
            action = e.target.value
            if action == "重播" or self.t >= self.motion[1][-1] and action == "播放":
                self.frame(0)
            self.last_tick = monotonic()
            self.playing = action != "暂停"
            self.visibility()

    def frame(self, t):
        q, times = self.motion
        self.t = min(t, times[-1])
        if self.t == times[-1]:
            self.playing = False
            self.visibility()
        self.time.value = round(self.t / times[-1] * 100, 1)
        self.render(at_time(q, times, self.t))

    def seek(self, e):
        if e.client_id is None:
            return
        with self.lock:
            if self.motion:
                self.playing = False
                self.frame(self.time.value * 0.01 * self.motion[1][-1])
                self.visibility()

    def scan(self, _):
        with self.lock:
            if self.active:
                return
            sig = self.map_key = self.signature()
            task, _arms, _idx, volume, step, z = sig
            points = grid(volume, z, step)
            self.count = len(points)
            self.rows = {}
            self.output.visible = False
            self.view.clear_map()
            self.active = Batch(self.folder, task, points)
            self.go.disabled = True
            self.controls.visible = True
            self.progress.content = note(f"正在读取缓存 · {self.count} 点")
            Thread(target=self.run, args=(self.active, sig), name="reach-grid", daemon=True).start()

    def run(self, job, sig):
        task, arms, idx, *_ = sig
        left = {}
        started = monotonic()

        def update(rows):
            with self.lock:
                if self.map_key != sig or job.cancel.is_set():
                    return
                if arms and job.task.side == "left":
                    left.update(rows)
                    self.progress.content = note(f"左臂 {len(left)}/{self.count} · 等待右臂对照")
                    return
                if arms:
                    rows = {pt: [left[pt][idx], pair[idx]] for pt, pair in rows.items()}
                self.rows.update(rows)
                self.dirty = True

        try:
            job.run(update)
            hits = job.cached
            if arms and not job.cancel.is_set():
                job.task = replace(task, side="right")
                job.run(update)
                hits += job.cached
            state = (
                "已取消"
                if job.cancel.is_set()
                else f"完成 · {monotonic() - started:.2f} 秒 · 缓存命中 {hits}"
            )
        except Exception as exc:  # noqa: BLE001 - relay asynchronous worker errors to Viser
            state = "扫描异常 · " + escape(str(exc))
        with self.lock:
            self.active = None
            self.go.disabled = False
            self.controls.visible = False
            if self.map_key == sig:
                self.draw()
                self.progress.content = note(f"{state} · {len(self.rows)}/{self.count} 点")

    def control(self, e):
        with self.lock:
            job = self.active
            if job is None:
                return
            action = e.target.value
            if action == "暂停":
                job.pause.set()
            if action == "继续":
                job.pause.clear()
            if action == "取消":
                job.cancel.set()
            self.progress.content = note({"暂停": "已暂停", "继续": "继续扫描", "取消": "正在收尾"}[action])

    def redraw(self, e):
        if e.client_id is not None:
            with self.lock:
                self.dirty = True

    def draw(self):
        self.dirty = False
        self.last_draw = monotonic()
        if not self.rows or not self.map_key:
            return
        sig = self.map_key
        task, arms, _idx, volume, step, _z = sig
        self.output.visible = True
        if self.active and not self.active.pause.is_set():
            self.progress.content = note(f"已计算 {len(self.rows)}/{self.count} 点")
        names = ("左臂", "右臂") if arms else ("原厂", f"实验 ±{task.j7:g}°")
        labels = ["共有", "仅" + names[1], "仅" + names[0], "未找到", "待确认"]
        present = {category(row, self.layer.value[0]) for row in self.rows.values()}
        self.legend.content = note(
            "　".join(
                f'<span style="color:rgb{c}">●</span> {label}'
                for i, (label, c) in enumerate(zip(labels, COLORS))
                if i in present and (i != 3 or self.show_all.value)
            )
        )
        stat = summary(self.rows, self.base.edge)
        self.stats.content = note(
            '<table style="width:100%;text-align:right"><tr><th>全域</th><th>A 限位</th><th>B 终点</th><th>C 路径</th></tr>'
            + "".join(
                "<tr><td>" + name + "</td>" + "".join(f"<td>{group['full'][k]}</td>" for k in "ABC") + "</tr>"
                for name, group in zip(names, stat)
            )
            + "</table>"
        )

        def pick(pt):
            with self.lock:
                if self.map_key != sig or self.teach:
                    return
                # On a one-sided result, replay the side that supplied the witness.
                result = category(self.rows[pt], self.layer.value[0])
                if result in (1, 2):
                    if arms:
                        self.arm.value = "右臂" if result == 1 else "左臂"
                    else:
                        self.limit.value = self.limit.options[0 if result == 1 else 1]
                for h, v in zip(self.coords[:3], pt):
                    h.value = float(v)
                self.changed()
                self.request(True)

        self.view.paint(task, self.rows, step, volume, self.layer.value[0], self.show_all.value, pick)
        self.visibility()

    def export(self, e):
        with self.lock:
            if not self.rows:
                return
            task, arms, idx, *_ = self.map_key
            rows = self.rows.copy()
            count = self.count
        data = report(task, rows, count, arm_limit=(task.j7 if idx else 43.0) if arms else None)
        i = int(e.target.value != "JSON")
        e.client.send_file_download("reach." + ("json", "md")[i], data[i], save_immediately=True)

    def close(self):
        if self.active:
            self.active.cancel.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
