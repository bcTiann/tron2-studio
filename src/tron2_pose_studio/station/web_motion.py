"""Tron2 GUI path, preset and controller-state handoff. Only the server supplies samples and speed."""

import json
import logging
import secrets
from dataclasses import dataclass, field, replace
from datetime import datetime
from threading import Event
from time import monotonic, sleep

import numpy as np

from ..presets import Pose
from ..reach.limits import CURRENT, planning_start
from ..reach.world import SLICES, Task, World
from .dual import PairWorld
from .link import near
from .quick_poses import GOALS, checked_preset, prepare_preset, preset_plan
from .timing import CHECK_STEP, parameterize
from .trial import TrialClient, check_unlocked, controller_info, preflight, run_stream
from .trial_plan import START_RAD, grid, prepare, proposal, require

logger = logging.getLogger(__name__)
POSE_METHODS = {"tron2.movep.v1": "MoveP", "tron2.movel.v1": "MoveL"}


@dataclass
class PathJob:
    plan: dict
    scene: object
    seconds: float | None
    release: bool = False
    cancel: Event = field(default_factory=Event)
    log: dict = field(default_factory=dict)
    mount_pairs: tuple = ()

    def mount_commands(self, pose):
        """Rebuild the single reviewed segment from measured joints. No MoveJ shortcut."""
        side = self.plan["side"]
        dual = side == "both"
        schema = "tron2.pair.v1" if dual else "tron2.path.v2"
        require(self.mount_pairs and self.plan.get("schema") == schema
                and self.plan.get("mode") == "direct", "Expected a reviewed separation")
        axes = slice(14) if dual else SLICES[side]
        path = np.asarray(self.plan["waypoints"], dtype=float)
        require(path.shape == (2, 14 if dual else 7) and np.isfinite(path).all()
                and np.allclose(path[0], self.scene.start[axes], rtol=0, atol=1e-8)
                and near(pose, Pose(self.scene.start, self.scene.openings)), "Start changed. Replan.")
        scene = replace(self.scene, start=pose.q, openings=pose.claws)
        task = Task(scene, "left" if dual else side, limits=CURRENT,
                    jaw_overlap_m=self.plan.get("jaw_overlap_m", 0.0))
        world = PairWorld(task) if dual else World(task)
        pairs = world.mount_exit_pairs(path[1], self.cancel, expected=self.mount_pairs)
        require(pairs is not None, "Separation changed. Replan from feedback.")
        # Direct timing is scalar progress along the exact checked segment.
        route = parameterize([world.task.start, path[1]])[0].scaled(self.plan["percent"])
        joints = route.sample(grid(route.duration))[0]
        commands = np.tile(np.asarray(pose.q, dtype=float), (len(joints), 1))
        commands[:, axes] = joints
        commands.setflags(write=False)
        return commands, {"frames": len(commands), "seconds": route.duration, "mount_exit": True}

    @property
    def method(self):
        if self.mount_pairs:
            return "ServoJ"
        if self.plan.get("schema") == "tron2.home.v1":
            return "Home"
        if self.plan.get("schema") in POSE_METHODS:
            return POSE_METHODS[self.plan["schema"]]
        return "MoveJ" if len(self.plan["waypoints"]) == 2 else "ServoJ"

    def start_controller(self, client, args):
        require(not self.cancel.is_set(), "Cancelled")
        if self.release:
            require(controller_state(args) == "ST_HOLDING", "Controller state changed. Confirm again.")
            require(not self.cancel.is_set(), "Cancelled")
            client.release_once()
            self.log["unhold"] = True
            # Wait for the acknowledged transition. Never retry an unhold.
            end = monotonic() + 2
            while controller_state(args) == "ST_HOLDING" and monotonic() < end:
                require(not self.cancel.wait(0.05), "Cancelled")
        check_unlocked(args)

    def direct_target(self, pose):
        """MoveJ receives both arms. Preserve the measured inactive arm."""
        if self.plan.get("schema") == "tron2.quick.v1":
            require(len(checked_preset(self.plan, self.scene)) == 2, "Multi-stage preset requires ServoJ")
        require(max(abs(np.subtract(self.plan["q"], pose.q))) <= START_RAD, "Start changed. Check feedback.")
        actual = replace(self.scene, start=pose.q, openings=pose.claws)
        side = self.plan["side"]
        goal = np.array(pose.q[:14], dtype=float)
        goal[slice(0, 14) if side == "both" else SLICES[side]] = self.plan["waypoints"][-1]
        table = side != "both" or self.plan.get("include_table", True)
        fixed_goal = self.plan.get("schema") in ("tron2.joints.v1", "tron2.quick.v1")
        overlap = 0.0 if fixed_goal else self.plan.get("jaw_overlap_m", 0.0)
        if not fixed_goal:
            planning_start(pose.q, CURRENT)
        # Keep inactive joints at their real positions for every collision sample.
        if side == "both":
            world = PairWorld(Task(actual, limits=CURRENT, jaw_overlap_m=overlap), include_table=table)
            arm = slice(0, 14)
        else:
            world = World(Task(actual, side, limits=CURRENT, jaw_overlap_m=overlap))
            arm = SLICES[side]
        check = world.check_contacts if fixed_goal else world.check_entry
        clear = check(pose.q[arm], goal[arm], CHECK_STEP)
        if not clear and side != "both" and self.plan.get("schema") in ("tron2.joints.v1", "tron2.path.v2"):
            clear = world.separating_wrist_path(pose.q[arm], goal[arm])
        require(clear, "Direct path blocked: " + world.failure)
        return goal.tolist()

    def move(self, client, pose):
        if self.method in POSE_METHODS.values():
            require(max(abs(np.subtract(self.plan["q"], pose.q))) <= START_RAD, "Start changed")
            goal = self.plan["tcp"]
        else:
            goal = self.direct_target(pose)
        require(not self.cancel.is_set(), "Cancelled")
        self.log.update(result="running", goal=goal, started_move=monotonic(), motion_attempts=1)
        client.timeout_sec = self.seconds + 2
        if self.method == "MoveL":
            self.log["ack"] = client.move_l(self.plan["side"], goal, self.seconds)
        elif self.method == "MoveP":
            self.log["ack"] = client.move_p(self.plan["side"], goal, self.seconds)
        else:
            self.log["ack"] = client.move_j(goal, self.seconds)
        # Acknowledgement may precede arrival. Do not allow another move
        # while the controller is performing its timed interpolation.
        sleep(max(0, self.log["started_move"] + self.seconds - monotonic()))
        client.check()
        self.log["result"] = self.method.lower() + "_accepted"

    def home(self, client, args):
        # SDK 3.5.6 acknowledges receipt asynchronously. Home has no joint target.
        require(not self.cancel.is_set(), "Cancelled")
        client.timeout_sec = 5
        self.log.update(result="running", motion_attempts=1)
        self.log["ack"] = client.home_once()
        self.log["result"] = "home_accepted"
        end = monotonic() + 60
        while monotonic() < end and not self.cancel.is_set():
            info = controller_info(args)
            require(info.get("sn") == args.robot_id, "Controller identity mismatch")
            if info.get("robot_state") == "ST_IDLE":
                self.log["result"] = "home_idle"
                return
            self.cancel.wait(0.25)
        self.log["error"] = "Home accepted, idle state unconfirmed"

    def execute(self, args):
        """Run on the link thread, with the normal joint + claw poller suspended."""
        now = datetime.now().astimezone()
        self.log.update(
            schema="tron2.motion.v3",
            method=self.method,
            seconds=self.seconds,
            live=True,
            started=now.isoformat(),
            plan=self.plan,
            result="blocked",
            motion_attempts=0,
        )
        client = TrialClient(args.robot_host, args.robot_port, args.robot_id, timeout_sec=2)
        try:
            require(not self.cancel.is_set(), "Cancelled")
            client.connect()
            client.ready(True)
            self.start_controller(client, args)
            if self.method == "Home":
                self.home(client, args)
                return
            measured = preflight(client)
            if self.method in ("MoveJ", "MoveP", "MoveL"):
                self.move(client, measured.pose)
                return
            if self.mount_pairs:
                commands, self.log["trial"] = self.mount_commands(measured.pose)
                start = preflight(client)
                require(near(measured.pose, start.pose), "Start changed. Replan.")
                run_stream(client, commands, start, self.cancel, self.log, live=True)
                return
            if self.plan["schema"] == "tron2.pair.v1":
                from .quick_poses import prepare_pair_route

                commands, self.log["trial"] = prepare_pair_route(self.plan, self.scene, measured.pose)
            elif self.plan["schema"] == "tron2.quick.v1":
                commands, self.log["trial"] = prepare_preset(self.plan, self.scene, measured.pose)
            else:
                commands, self.log["trial"] = prepare(self.plan, self.scene, args.robot_id, measured.pose)
            start = preflight(client)
            run_stream(client, commands, start, self.cancel, self.log, live=True)
        except Exception as exc:  # noqa: BLE001 - report transport and planner failures to the UI
            if self.log["result"] != "home_accepted":
                self.log["result"] = "aborted" if self.log["motion_attempts"] else "blocked"
            self.log["error"] = str(exc)
            logger.warning("Tron2 GUI path stopped: %s", exc)
        finally:
            client.close()
            try:
                args.reach_cache.mkdir(parents=True, exist_ok=True)
                path = args.reach_cache / now.strftime("studio-%Y%m%d-%H%M%S-%f.json")
                with path.open("x") as out:
                    json.dump(self.log, out, allow_nan=False)
            except (OSError, ValueError, TypeError):
                logger.exception("Failed to save Tron2 GUI path log")


def controller_state(args):
    info = controller_info(args)
    require(info.get("sn") == args.robot_id, "Controller identity mismatch")
    if info.get("robot_state") == "ST_IDLE":
        return "ST_IDLE"
    if info.get("working_mode") not in (None, "developer_mode"):
        return "mode"
    return str(info.get("robot_state") or "unknown")


class WebMotion:
    def __init__(self):
        self.review = self.job = self.pending = None
        self.phase = "idle"
        self.error = ""
        self.residual = None
        self.disconnect()

    def disconnect(self):
        self.reset()
        self.controller = "checking"
        self.probe = None
        self.next_probe = 0

    def reset(self):
        if self.job:
            self.job.cancel.set()
        if self.pending:
            self.pending[-1].set()
        self.pending = self.review = self.job = self.residual = None
        self.phase, self.error = "idle", ""

    def poll(self, s):
        if not s.link.owner or s.link.busy:
            return
        if self.probe and self.probe.done():
            try:
                self.controller = self.probe.result()
            except (OSError, ValueError, TypeError, AttributeError):
                self.controller = "unknown"
            self.probe = None
        if not self.probe and monotonic() >= self.next_probe:
            self.next_probe = monotonic() + 1.5
            self.probe = s.pool.submit(controller_state, s.link.args)

    def available(self, s):
        link = s.link
        return bool(
            link.args.enable_motion
            and not link.demo
            and not link.busy
            and link.owner
            and link.present(link.owner)
            and (getattr(link.args, "studio_sources", False) is True or len(s.peers) == 1)
            and (not s.dual or getattr(link.args, "studio_sources", False) is True)
            and s.page == "workspace"
            and not s.dragging
            and not s.execution
        )

    def can_home(self, s):
        return self.controller in ("ST_DEVED", "ST_HOLDING") and self.available(s) and not self.pending

    def live_start(self, s):
        """Presets and explicit joints use the robot, independently of the IK workspace start."""
        f = s.link.latest
        return bool(
            f
            and f.verified
            and f.fresh()
            and s.link.stable
            and s.link.args.bundle
            and not (s.editors or s.inspector is not None or s.program.preview or s.vision.inspect)
        )

    def can_preset(self, s):
        return self.controller in ("ST_DEVED", "ST_HOLDING") and self.available(s) and self.live_start(s)

    def can_move_joints(self, s):
        return bool(
            self.controller == "ST_DEVED"
            and self.available(s)
            and not self.pending
            and self.live_start(s)
            and s.status == "joint_target"
            and s.joint_command() is not None
        )

    def ready(self, s):
        return bool(
            self.controller in ("ST_DEVED", "ST_HOLDING")
            and self.available(s)
            and not self.pending
            and s.route
            and s.index == 0
            and s.source == "feedback"
            and s.diagnostics.preflight(s)["status"] == "checked"
        )

    def valid_review(self, s):
        if self.review is None:
            return False
        rev, route, details, _ = self.review
        action = details.get("action")
        if self.controller != details["controller"]:
            return False
        if action == "home":
            return self.can_home(s)
        if rev != s.revision or s.percent != details["percent"]:
            return False
        if action == "joints":
            return self.can_move_joints(s)
        if action in GOALS:
            return self.can_preset(s)
        return route is s.route and self.ready(s)

    def offer(self, s, details, plan=None):
        details["controller"] = self.controller
        details["release"] = self.controller == "ST_HOLDING"
        if details.get("action") == "home":
            details["method"] = "Home"
        elif plan and plan.get("schema") in POSE_METHODS:
            details["method"] = POSE_METHODS[plan["schema"]]
        else:
            count = len(plan["waypoints"]) if plan else len(s.route.vertices)
            details["method"] = "MoveJ" if count == 2 else "ServoJ"
            if plan:
                details["includeTable"] = plan["include_table"]
        if not details.get("action") and getattr(s.route, "mount_pairs", ()):
            details.update(mountExit=True, method="ServoJ",
                           maxDegrees=float(np.rad2deg(abs(s.route.vertices[1] - s.route.vertices[0])).max()))
        details["token"] = secrets.token_urlsafe(24)
        self.review = (s.revision, s.route, details, plan)
        s.playing = False

    def planned(self, s, future):
        if not self.pending or self.pending[0] is not future:
            return
        _, rev, percent, _ = self.pending
        self.pending = None
        self.phase = "idle"
        try:
            plan, details = future.result()
            require(
                rev == s.revision and percent == s.percent and self.can_preset(s), "Start or settings changed"
            )
            self.offer(s, details, plan)
        except Exception as exc:  # noqa: BLE001 - surface planner and collision failures
            self.phase = "stopped"
            self.error = str(exc) or "Cancelled"

    def action(self, s, uid, value):
        link = s.link
        require(uid and uid == link.owner and link.args.enable_motion, "No motion session")
        if value == "stop":
            if self.job:
                self.job.cancel.set()
            return
        if value == "cancel":
            self.review = None
            if self.pending:
                self.reset()
            return
        action, key = value
        if action == "preset" and key == "home":
            require(self.can_home(s), "Home unavailable")
            self.reset()
            self.offer(s, {"action": "home"}, {"schema": "tron2.home.v1"})
            return
        if action == "preset":
            require(key in GOALS and self.can_preset(s) and not self.pending, "Preset unavailable")
            self.reset()
            cancel = Event()
            measured = link.latest.pose
            future = s.pool.submit(
                preset_plan,
                replace(s.scene, start=measured.q, openings=measured.claws),
                key,
                s.percent,
                s.target.offset,
                cancel,
                not getattr(link.args, "presets_without_table", False),
            )
            self.phase = "planning"
            self.pending = (future, s.revision, s.percent, cancel)
            future.add_done_callback(lambda f: s.post("presetPlanned", f))
            return
        if action == "joints":
            require(key == [s.revision, s.percent] and self.can_move_joints(s), "Joint target changed")
            side, goal = s.joint_command()
            q = link.latest.pose.q
            start = np.asarray(q[:14] if side == "both" else q[SLICES[side]])
            require(goal.shape == start.shape and np.isfinite(goal).all(), "Invalid joint target")
            # Only the duration and endpoint go to MoveJ. No local trajectory.
            delta = float(np.max(np.abs(goal - start)))
            seconds = max(0.4, 1.5 * delta * 100 / s.percent)
            require(seconds <= 600, "MoveJ duration exceeds 600 s")
            self.reset()
            self.offer(
                s,
                {"action": "joints", "side": side, "seconds": seconds, "percent": s.percent},
                {
                    "schema": "tron2.joints.v1",
                    "side": side,
                    "q": list(q),
                    "waypoints": [start.tolist(), goal.tolist()],
                    "percent": s.percent,
                    "include_table": s.scene.table_enabled,
                },
            )
            return
        if action == "review":
            require(self.ready(s) and key == [s.revision, s.percent], "Path changed")
            task, _ = s.task()
            if s.dual:
                require(s.route.vertices.shape[1] == 14, "Expected paired trajectory")
                plan = {
                    "schema": "tron2.pair.v1",
                    "jaw_overlap_m": getattr(task, "jaw_overlap_m", 0.0),
                    "include_table": True,
                    "side": "both",
                    "q": list(s.scene.start),
                    "waypoints": s.route.vertices.tolist(),
                    "percent": s.percent,
                    "mode": s.route.mode,
                }
                self.offer(
                    s, {"side": "both", "seconds": float(s.route.duration), "percent": s.percent}, plan
                )
                return
            plan = None
            if getattr(s.route, "mode", None) in POSE_METHODS.values():
                plan = dict(schema=f"tron2.{s.route.mode.lower()}.v1", side=s.side, q=list(s.scene.start),
                            tcp=list(s.route.tcp), waypoints=s.route.vertices.tolist())
            world = World(task)
            a, b = (world.fk(row)[0] for row in s.route.vertices[[0, -1]])
            self.offer(
                s,
                {
                    "side": s.side,
                    "distance": float(np.linalg.norm(b - a) * 100),
                    "seconds": float(s.route.duration),
                    "percent": s.route.percent,
                },
                plan,
            )
            return
        require(
            action == "confirm" and self.valid_review(s) and key == self.review[2]["token"],
            "Stale confirmation",
        )
        _, _, details, plan = self.review
        self.review = None
        self.job = PathJob(
            plan or proposal(*s.task(), s.route, link.args.robot_id),
            s.scene,
            details.get("seconds"),
            details["release"],
            mount_pairs=s.route.mount_pairs if details.get("mountExit") else (),
        )
        s.diagnostics.complete(s, "interrupted")
        s.playing = False
        self.phase, self.error, self.residual = "running", "", None
        link.busy = True
        link.web_job = self.job

    def finished(self, s, epoch, job):
        if epoch != s.link.epoch or job is not self.job:
            return
        self.next_probe = 0
        self.probe = None
        self.controller = "checking"
        self.endpoint = None if job.method == "Home" else np.asarray(job.plan["waypoints"][-1])
        self.job = None
        self.phase = "syncing"
        self.error = str(job.log.get("error", ""))
        if job.log.get("result") not in ("stream_complete", "movej_accepted", "movep_accepted", "movel_accepted", "home_idle") and not self.error:
            self.error = "Stream interrupted"
        self.residual = job.log.get("end_error_deg")
        s.link.latest = None
        s.link.stable = False
        s.source = "frozen"
        s.diagnostics.invalidate()

    def synced(self, s):
        if self.endpoint is None:
            self.phase = "stopped" if self.error else "homed"
            return
        measured = (
            s.link.latest.pose.q[:14] if len(self.endpoint) == 14 else s.link.latest.pose.q[SLICES[s.side]]
        )
        self.residual = float(np.max(abs(np.rad2deg(self.endpoint - measured))))
        self.phase = "stopped" if self.error else "sent"

    def state(self, s):
        self.poll(s)
        ready = self.ready(s)
        if self.review and not self.valid_review(s):
            self.review = None
        progress = 0
        if self.job:
            log = self.job.log
            progress = len(log.get("sent", [])) / max(1, log.get("trial", {}).get("frames", 0))
        return {
            "ready": ready,
            "controller": self.controller,
            "home": self.can_home(s),
            "preset": self.can_preset(s) and not self.pending,
            "method": self.job.method if self.job else None,
            "tableFreePresets": getattr(s.link.args, "presets_without_table", False),
            "review": self.review[2] if self.review else None,
            "phase": self.phase,
            "error": self.error,
            "residual": self.residual,
            "progress": progress,
        }
