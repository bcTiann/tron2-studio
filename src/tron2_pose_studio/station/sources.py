"""One shared workspace. Only events from the selected source can affect it."""

from dataclasses import replace
from math import isfinite
from threading import Thread
from time import monotonic

import numpy as np

from ..reach.limits import CURRENT
from .isaac import Isaac, split_axes, stack_blocks_scene
from .web_motion import WebMotion
from .workbench import Table, fit_table


class Sources:
    def __init__(self, args, scene, post):
        self.args, self.post = args, post
        self.has_sim = bool(getattr(args, "isaac_host", None))
        self.has_robot = bool(getattr(args, "robot_host", None))
        self.has_camera = bool(getattr(args, "camera_host", None))
        self.current = "none"
        self.sim_limits = None
        self.sim_obstacles = ()
        self.generation = 0
        self.sim = None
        self.table = Table(scene.height, scene.edge, scene.table_yaw, scene.table_enabled)
        self.fit_status = "idle"
        self.frames = []
        self.ticket = 0
        self.home = None
        self.quick = {}
        self.quick_id = 0
        self.quick_error = ""
        self.preset = None

    def close(self):
        if self.sim:
            sim, self.sim = self.sim, None
            sim.close()

    def start_sim(self, s):
        if self.sim:
            return

        def notify(key, value=None):
            self.post("_sim", (sim, key, value))

        sim = self.sim = Isaac(self.args, s.vision.cal, notify)
        sim.worker.start()

    def consume(self, s, events, now):
        active = []
        for key, value, uid in events:
            if key != "_sim":
                active.append((key, value, uid))
                continue
            sim, name, data = value
            if sim is not self.sim:
                continue
            if s.isaac is sim:
                active.append((name, data, None))
            elif name in ("_camera", "_joints"):
                sim.pop(name)
            elif name == "_lost" and data in (None, sim.stream):
                sim.status = "lost"
        if s.isaac:
            return s.isaac.consume(s, active, now)
        return active, False

    def busy(self, s):
        return bool(
            s.link.busy or self.quick or (s.motion and s.motion.pending) or (s.isaac and s.isaac.busy)
        )

    def switch(self, s, key, uid):
        if (key in ("sim", "startSim") and not self.has_sim) or (key == "robot" and not self.has_robot):
            raise ValueError("Source not configured")
        if key == "startSim":
            self.start_sim(s)
            return
        if key == "stopSim":
            if self.current == "sim":
                self.switch(s, "none", uid)
            sim, self.sim = self.sim, None
            if sim:
                Thread(target=sim.close, daemon=True).start()
            return
        if key not in ("none", "sim", "robot") or self.busy(s):
            raise ValueError("Source unavailable")
        if key == self.current and key != "robot":
            if key == "sim" and self.sim and self.sim.status == "lost":
                self.sim.action(s, ["retry", s.revision])
            return
        if key == "robot" and s.link.owner:
            return
        if key == "robot" and s.link.thread and s.link.thread.is_alive():
            raise ValueError("Previous connection closing")
        if s.teach:
            s.leave(False)
        if self.current != "robot":
            self.sim_limits = s.limits
            self.sim_obstacles = s.scene.obstacles
        elif self.sim_limits:
            s.scene = replace(s.scene, obstacles=self.sim_obstacles)
            s.limits = self.sim_limits
        if s.link.owner:
            s.close_monitor("idle")
        from .camera_edit import EditHistory
        s.edits = {name: EditHistory() for name in ("left", "right")}
        self.generation += 1
        self.ticket += 1
        self.quick, self.quick_error, self.preset, self.home = {}, "", None, None
        self.current = key
        s.offline = key != "robot"
        self.frames = []
        self.fit_status = "idle"
        s.vision.close()
        s.vision.isaac = key == "sim"
        s.delivered.clear()
        s.isaac = s.motion = None
        s.diagnostics.reset()
        s.previous = s.before = s.pinned = s.undo_target = None
        s.source = "frozen"
        s.dragging = False
        if key == "sim":
            self.start_sim(s)
            sim = s.isaac = self.sim
            sim.pose = None
            if sim.status != "lost":
                sim.status = "starting"
            s.vision.status = "loading"
            s.scene = stack_blocks_scene(replace(s.scene, table_enabled=True, table_yaw=0.0))
        elif key == "robot":
            s.scene = replace(s.scene, obstacles=())
            self.table.install(s)
            s.limits = CURRENT
            if self.args.enable_motion:
                s.motion = WebMotion()
            if self.table.enabled and self.has_camera:
                self.request_fit()
            else:
                self.fit_status = "idle" if self.table.enabled else "disabled"
            if self.has_camera:
                s.vision.start_live()
            s.link.connect(uid, s.scene)
        s.scenery.focus = -1
        s.scenery.paint(s.scene)
        self.refresh(s, defer=key != "none")

    def refresh(self, s, defer=False):
        for t in (s.target, s.partner):
            if t is not None:
                t.height = s.scene.height
                if t.frame == "table":
                    t.reference("table")
        s.previous = s.undo_target = None
        s.invalidate(defer=defer)
        if defer:
            s.status = "syncing"

    def request_fit(self):
        self.frames = []
        self.ticket += 1
        self.fit_status = "sampling"
        self.last_stamp = None
        self.deadline = monotonic() + 12

    def sample(self, s):
        if self.fit_status != "sampling" or self.busy(s):
            return
        head = s.vision.views.get("head")
        if head is None or head.frame.depth is None or self.last_stamp == head.frame.timestamp_ns:
            return
        self.last_stamp = head.frame.timestamp_ns
        points = head.points(4)[0]
        if s.vision.mask:
            if hasattr(head.frame, "pose"):
                s.vision.mask.update(head.frame.pose, s.vision.openings)
            points = points[s.vision.mask.keep(points)]
        self.frames.append(points)
        if len(self.frames) >= 5:
            self.fit_status = "fitting"
            ticket = self.ticket
            future = s.pool.submit(fit_table, self.frames)
            self.frames = []
            future.add_done_callback(lambda f: self.post("_fit", (ticket, f)))

    def installed(self, s, table):
        self.ticket += 1
        self.frames = []
        self.table = table
        self.fit_status = "ready" if table.enabled else "disabled"
        table.install(s)
        self.refresh(s)

    def fitted(self, s, ticket, future):
        if ticket != self.ticket or self.current != "robot":
            return
        try:
            table = future.result()
        except (ValueError, ArithmeticError, RuntimeError):
            self.fit_status = "failed"
            return
        if self.busy(s) or s.teach:
            self.fit_status = "failed"
            return
        self.installed(s, table)

    def feedback(self, s):
        if self.current != "robot" or not s.link.latest:
            return None
        pose = s.link.latest.pose
        q = [*np.rad2deg(pose.q[14:]).tolist(), *pose.claws]
        if self.home is None:
            self.home = q[:2]
        return q

    def control(self, s, motion):
        if self.current != "robot":
            return None
        feedback = self.feedback(s)
        live = bool(feedback and s.link.latest.fresh() and s.link.latest.verified)
        ready = live and motion and motion["controller"] in ("ST_DEVED", "ST_HOLDING")
        active = not (s.vision.inspect or s.program.preview or s.editors or s.dragging or s.teach)
        check = s.diagnostics.preflight(s) if feedback else {}
        settling = self.fit_status in ("sampling", "fitting")
        return {
            "real": True,
            "mountReview": motion["review"] if motion and (motion.get("review") or {}).get("mountExit") else None,
            "check": check.get("status"),
            "mode": (motion or {}).get("controller"),
            "inDev": bool(ready),
            "canStop": bool(motion and motion["method"] == "ServoJ" and s.link.busy),
            "executing": bool(motion and motion["phase"] in ("running", "syncing")),
            "status": (
                "live" if live else "lost" if not s.link.owner else "starting" if not feedback else "stale"
            ),
            "feedback": feedback,
            "ranges": Isaac.ranges(s),
            "home": self.home,
            "quick": self.quick,
            "canAdjust": bool(ready and not s.link.busy and not self.preset and active),
            "busy": self.busy(s),
            "planning": bool(s.motion and s.motion.pending),
            "preset": self.preset,
            "presetIssue": None,
            "aligned": check.get("aligned", False),
            "outsideLimits": check.get("status") == "limits",
            "canPreset": bool(ready and active and motion["preset"] and not settling),
            "available": bool(active and motion and motion["ready"] and not settling),
            "jointReady": bool(active and motion and not settling and s.motion.can_move_joints(s)),
            "jointComplete": s.status == "joint_target" and s.joint_command() is not None,
            "error": self.quick_error or (motion or {}).get("error", ""),
            "fps": s.vision.fps,
            "hz": s.diagnostics.live.get("poll_hz", 0),
        }

    def state(self, s):
        return {
            "current": self.current,
            "generation": self.generation,
            "running": self.sim is not None,
            "simAvailable": self.has_sim,
            "robotAvailable": self.has_robot,
            "cameraAvailable": self.has_camera,
            "table": self.table.state(),
            "fit": self.fit_status,
            "busy": self.busy(s),
            "writable": self.args.enable_motion,
            "cameraError": s.vision.error,
        }

    def adjust(self, s, changes):
        if not changes or not isinstance(changes, dict) or not s.motion:
            raise ValueError("Unavailable")
        if not self.control(s, s.motion.state(s))["canAdjust"]:
            raise ValueError("Inactive")
        changes, settings = split_axes(changes)
        lo, hi = Isaac.ranges(s)
        for k, v in changes.items():
            if (
                k not in ("0", "1", "2", "3")
                or type(v) not in (float, int)
                or not isfinite(v)
                or not lo[int(k)] <= v <= hi[int(k)]
            ):
                raise ValueError("Invalid channel")
        if not self.quick:
            s.invalidate(defer=True)
        self.quick_error = ""
        self.quick.update(changes)
        self.quick_id += 1
        payload = {k: (round(v), *settings[k]) if k in settings else v for k, v in changes.items()}
        s.link.queue_axes(self.quick_id, payload)

    def real_action(self, s, action, revision):
        m, uid = s.motion, s.link.owner
        if action == "stop" and m:
            m.action(s, uid, "cancel" if m.pending else "stop")
            self.preset = None
            return
        if revision != s.revision or not uid or self.busy(s):
            return
        if action == "sync" and not s.teach:
            s.source = "frozen"
            s.sync()
            return
        if not m:
            return
        state = self.control(s, m.state(s))
        self.quick_error = ""
        if action in ("prepare", "park") and state["canPreset"]:
            m.action(s, uid, ["preset", action])
            self.preset = action
        elif action == "moveJ" and state["jointReady"]:
            m.action(s, uid, ["joints", [revision, s.percent]])
            self.dispatch(s)
        elif action == "run" and state["available"]:
            m.action(s, uid, ["review", [s.revision, s.percent]])
            if not (m.review and m.review[2].get("mountExit")):
                self.dispatch(s)

    def dispatch(self, s):
        m = s.motion
        try:
            if m.review:
                m.action(s, s.link.owner, ["confirm", m.review[2]["token"]])
        finally:
            if not s.link.busy:
                self.preset = None

    def action(self, s, uid, value):
        gen, key, val = value
        if gen != self.generation or uid not in s.peers or uid not in s.access:
            return
        if key == "source":
            self.switch(s, val, uid)
        elif self.current == "sim" and key == "motion":
            s.isaac.action(s, val)
        elif self.current == "sim" and key == "axes":
            s.isaac.adjust(s, val)
        elif self.current == "robot":
            if key == "motion":
                if val[0] in ("confirmExit", "cancelExit"):
                    m = s.motion
                    if (not m or not m.review or not m.review[2].get("mountExit")
                            or val[1] != m.review[2]["token"]):
                        return
                    if val[0] == "cancelExit":
                        m.action(s, s.link.owner, "cancel")
                    elif not self.busy(s) and self.control(s, m.state(s))["available"]:
                        m.action(s, s.link.owner, ["confirm", val[1]])
                    return
                self.real_action(s, *val)
            elif key == "axes":
                self.adjust(s, val)
            elif key == "table" and not self.busy(s) and not s.teach:
                if val == "fit":
                    if not self.has_camera:
                        raise ValueError("Camera not configured")
                    self.request_fit()
                elif val == "toggle":
                    self.installed(s, replace(self.table, enabled=not self.table.enabled))
                else:
                    height, edge, yaw = val
                    self.installed(s, Table(height / 100, edge / 100, float(np.deg2rad(yaw))))
