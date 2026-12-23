"""Single-writer simulation with asynchronous, revision-checked IK and planning."""

import json
import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
from viser._messages import RunJavascriptMessage
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from ..prepare import PARK_RAD
from ..presets import Pose
from ..reach.batch import Cache
from ..reach.limits import CURRENT, LEGACY, Limits, planning_start
from ..reach.native import library
from ..reach.planning import evaluate
from ..reach.seeds import init_worker
from ..reach.world import MAX_JAW_OVERLAP_M, READY, SLICES, Scene, Task, World
from ..tcp import SDK_FROM_TOOL
from . import camera_edit, project
from .diagnostics import Diagnostics
from .dual import PairWorld, pair_tasks, solve_pair
from .executor import Run
from .link import Link, near
from .metrics import measure
from .nearby import FAILURES, move_grasp, search_nearby
from . import curobo
from .scan import DETOUR, cache_id
from .scene import Viewport
from .scenery import Scenery
from .sequence import MAX_STEPS, Program, Step, demo, exact
from .survey import DELAY, Survey
from .target import Target
from .timing import CHECK_STEP, parameterize
from .vision import Vision
from .web_motion import WebMotion

logger = logging.getLogger(__name__)
WEB = Path(__file__).parent
PROFILES = {"current": CURRENT, "legacy": LEGACY}
CHOICES = {
    "side": ("left", "right"),
    "page": ("workspace", "teach"),
    "mode": ("all", "rotate", "move", "hide"),
}
ACTIONS = set(CHOICES) | {
    "planner",
    "cameraEdit",
    "view",
    "program",
    "dual",
    "vision",
    "obstacle",
    "pinIK",
    "goalJoint",
    "nearby",
    "inspectIK",
    "project",
    "link",
    "diagnostics",
    "robotPath",
    "isaac",
    "quickControl",
    "device",
    "restore",
    "asStart",
    "layer",
    "reset",
    "pivot",
    "frame",
    "pose",
    "offset",
    "joint",
    "claw",
    "profile",
    "custom",
    "adopt",
    "align",
    "plan",
    "solution",
    "seek",
    "play",
    "cancel",
    "scan",
    "speed",
    "trajectory",
    "simulate",
    "loop",
    "jump",
}


def finite(value, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError("Out of range")
    return float(value)


def solve(task, cm, plan, cached, cancel, folder):
    if library():
        # Share at most the last two banks via the thread-local solver LRU.
        init_worker({})
    # A picked grid point can supply a first witness. Continue the full
    # single-target search and revalidate any cached path in the planner.
    point = tuple(np.round(cm, 8))
    cache = Cache(folder)
    try:
        if cached is None:
            for prefix in ("single:", ""):
                cached = cache.get(prefix + cache_id(task, True), point)
                if cached:
                    break
            if not cached:
                if curobo.enabled(task):
                    # A GPU witness is just another seed. Single-target FK, collision
                    # checks, direct interpolation and OMPL still run locally.
                    cached = cache.get(curobo.endpoint_id(task), point)
                if not cached:
                    cached = cache.get(cache_id(task, False), point)
        result = evaluate(task, cm, preview=not plan, single=True, cached=cached, cancel=cancel)
        if plan and result["C"] and not cancel.is_set():
            cache.put("single:" + cache_id(task, True), point, dict(result, tree=[]))
        if not plan and cached and cached.get("C"):
            result["replay"] = cached["paths"][:1]
    finally:
        cache.close()
    result["free"].sort(key=lambda q: np.max(np.abs(task.start - q)))
    if result["paths"]:
        best = result["paths"][0]["path"][-1]
        result["free"].sort(key=lambda q: np.linalg.norm(np.subtract(best, q)))
    result["scores"] = measure(task, result["free"], cancel)
    return result


def reviewed(tasks, cancel, solver, *args):
    """Inspect the complete selected polyline in the planning worker, including cached paths."""
    result = solver(*args)
    if result.get("status") == "invalid_start" and result.get("free") and (
        (solver is solve and args[2]) or (solver is exact and args[3])
        or (solver is solve_pair and args[1])
    ) and "base_Link" in result.get("contact", ""):
        # A selected, direct departure only. No automatic retreat or cached C result.
        from ..reach.planning import candidate as preview_candidate

        task = tasks[0][0]
        probe = PairWorld(task) if len(tasks) == 2 else World(task)
        for goal in result["free"]:
            if cancel.is_set():
                return result
            if probe.mount_exit_pairs(goal, cancel):
                path = preview_candidate([probe.task.start, goal], "C1")
                result = dict(result, status="ok", paths=[dict(path, mountExit=True)])
                break
        else:
            return result
    if len(tasks) == 1 and result.get("status") == "invalid_start" and (
        (solver is solve and args[2]) or (solver is exact and args[3])
    ):
        # Inspect explicit, single-target plans only. Don't seed OMPL with
        # a colliding state or alter the global reachability map.
        task, _ = tasks[0]
        from ..reach.planning import candidate as make_candidate

        probe = World(task)
        for goal in result["free"]:
            if cancel.is_set():
                return result
            if probe.separating_wrist_path(task.start, goal):
                path = make_candidate([task.start, goal], "C1")
                result = dict(result, status="ok", C=True, paths=[dict(path, escape=True)])
                break
        else:
            # The far target need not be a good initial separation direction.
            # Start ordinary collision checks again at the clear waypoint.
            waypoint = probe.wrist_exit()
            if waypoint is not None:
                for goal in result["free"]:
                    if cancel.is_set():
                        return result
                    if probe.check([waypoint, goal], CHECK_STEP):
                        path = make_candidate([task.start, waypoint, goal], "C2")
                        result = dict(result, status="ok", C=True, paths=[dict(path, escape=True)])
                        break
    if not result["paths"] or cancel.is_set():
        return result
    first = tasks[0][0]
    world = PairWorld(first) if len(tasks) == 2 else World(first)
    for candidate in result["paths"]:
        if cancel.is_set():
            break
        path = np.asarray(candidate["path"])
        if not np.allclose(path[0], world.task.start, atol=1e-8, rtol=0):
            continue
        if not all(
            World(task).endpoint(path[-1, 7 * i : 7 * i + 7], task.target(cm))
            for i, (task, cm) in enumerate(tasks)
        ):
            continue
        mount_pairs = ()
        if candidate.get("mountExit"):
            if len(path) != 2:
                continue
            mount_pairs = world.mount_exit_pairs(path[1], cancel)
            if not mount_pairs:
                continue
        elif not world.check(path, CHECK_STEP) and not (
            candidate.get("escape") and world.exit_route(path)
        ):
            continue
        route, trace = parameterize(path, None if candidate.get("escape") else world.check)
        if mount_pairs:
            route = replace(route, mount_pairs=mount_pairs)
        # A rejected first candidate can change which IK solution is shown first.
        free = result["free"]
        order = sorted(range(len(free)), key=lambda i: np.linalg.norm(path[-1] - free[i]))
        result["free"] = [free[i] for i in order]
        if result.get("scores"):
            result["scores"] = [result["scores"][i] for i in order]
        return dict(result, paths=[candidate], route=route, trace=trace)
    return dict(result, paths=[], C=False, status="review_failed")


class Station:
    isaac = None
    sources = None
    planner = "studio"
    movep = movel = None
    linear_due = linear_preview = None
    linear_ready = False

    def __init__(self, server, args, calibration, urdf):
        unified = getattr(args, "studio_sources", False)
        if not unified and getattr(args, "isaac_host", None):
            from .isaac import Isaac

            if not args.offline or args.enable_motion:
                raise ValueError("Isaac is simulation only")
            self.isaac = Isaac(args, calibration, self.post)
        self.motion = WebMotion() if args.enable_motion and not unified else None
        self.stop = Event()
        self.queue = Queue()
        self.server = server
        self.record = args.record
        self.offline = args.offline or unified
        self.link = Link(
            args,
            self.post,
            lambda uid: (
                not self.stop.is_set()
                and uid in self.access
                and (unified or len(self.access) == 1)
                and self.peers.get(uid) is not None
            ),
        )
        # Tron2 GUI never uses the legacy MoveJ branch.
        self.link.capable = False
        self.diagnostics = Diagnostics(args.reach_cache)
        self.execution = self.last_run = self.hold = None
        self.show_result = False
        self.program = Program()
        self.before = None
        self.pinned = None
        self.previous = None
        self.editors = set()
        self.dirty = False
        self.scene = Scene.load(args.collision_xml, calibration)
        if self.isaac:
            from .isaac import stack_blocks_scene

            self.scene = stack_blocks_scene(self.scene)
        self.target = Target(self.scene.height)
        self.dual = False
        self.partner = None
        self.scenery = Scenery(server.scene, self.post)
        self.vision = Vision(args, calibration, server.scene, self.post)
        if unified:
            from .sources import Sources
            from .workbench import SelfMask

            self.sources = Sources(args, self.scene, self.post)
            self.vision.isaac = False
            self.vision.mask = SelfMask(self.scene)
        if unified or self.isaac:
            from .depth_volume import library
            self.vision.volume_available = library() is not None
            if self.vision.volume_available and self.vision.mask is None:
                from .workbench import SelfMask
                self.vision.mask = SelfMask(self.scene)
        self.section_sent = {}
        self.overhead_clients = set()
        self.delivered = {}
        self.page = "workspace"
        self.mode = "all"
        self.side = "left"
        self.selected = 0
        self.limits = CURRENT
        self.custom = CURRENT
        self.source = "ready"
        self.dragging = False
        self.view = Viewport(server, self.scene, urdf, bool(args.bundle), self.post)
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="studio")
        self.edits = {k: camera_edit.EditHistory() for k in SLICES}
        self.sent_overlay = {}
        self.survey = Survey(server, self.post, args.reach_cache)
        planner_host = getattr(args, "planner_host", None) or getattr(args, "isaac_host", None)
        planner_root = getattr(args, "planner_root", None) or getattr(args, "isaac_root", None)
        if planner_host and planner_root:
            from .movep import Planner

            self.movep = Planner(planner_host, planner_root)
            self.movel = Planner(planner_host, planner_root)
        self.auto = True
        self.auto_due = None
        self.cancel = Event()
        self.speed = 1.0
        self.percent = 50
        self.derivative = 0
        self.loop = False
        self.chart = None
        self.hover_ik = self.anchor_ik = self.inspector = None
        self.undo_target = None
        self.near_future = None
        self.near_state = "idle"
        self.near_rows = []
        self.revision = 0
        self.pending = None
        self.result = None
        self.index = 0
        self.route = None
        self.playing = False
        self.t = 0
        self.peers = {}
        self.access = {}
        self.status = "solving"
        self.contact = ""
        self.notice = ""
        self.gesture = None
        self.port = server.get_port()
        self.bridge = serve(
            self.channel,
            "127.0.0.1",
            0,
            origins=[f"http://{host}:{self.port}" for host in ("localhost", "127.0.0.1")],
            max_size=6_000_000,
            compression=None,
        )
        self.socket_port = self.bridge.socket.getsockname()[1]

    def start(self):
        Thread(target=self.bridge.serve_forever, daemon=True).start()
        self.server.on_client_connect(self.connect)
        self.server.on_client_disconnect(self.disconnected)
        self.invalidate()
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()
        if self.isaac:
            self.vision.status = "loading"
            self.isaac.worker.start()

    def close(self):
        self.stop.set()
        if self.execution:
            self.execution.cancel.set()
            self.execution.thread.join(timeout=1)
        if self.sources:
            self.sources.close()
        elif self.isaac:
            self.isaac.close()
        self.link.close()
        if self.motion and self.link.thread:
            self.link.thread.join(timeout=4)
        self.program.cancel.set()
        self.bridge.shutdown()
        if hasattr(self, "worker"):
            self.worker.join(timeout=2)
        self.vision.close()
        self.cancel.set()
        for planner in (self.movep, self.movel):
            if planner:
                with planner.lock:
                    planner.close()
        self.survey.close()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def disconnected(self, client):
        uid = str(client.client_id)
        self.sent_overlay.pop(uid, None)
        self.section_sent.pop(uid, None)
        self.access.pop(uid, None)
        self.survey.view.viewport_heights.pop(uid, None)
        self.post("viewerLeft", uid)

    def connect(self, client):
        uid = str(client.client_id)
        self.access[uid] = token = secrets.token_urlsafe(24)
        config = {
            "sectionWorker": (WEB / "section_worker.js").read_text(),
            "endpoint": f"ws://127.0.0.1:{self.socket_port}/{uid}/{token}",
            "css": (WEB / "studio.css").read_text() + (WEB / "camera_edit.css").read_text(),
        }
        source = "const config=" + json.dumps(config) + ";\n" + (WEB / "studio.js").read_text().replace(
            "/* CAMERA_EDIT */", (WEB / "camera_edit.js").read_text()
        )
        client._websock_connection.queue_message(RunJavascriptMessage(source))

    def channel(self, socket):
        parts = socket.request.path.split("/")
        if len(parts) != 3 or self.access.get(parts[1]) != parts[2]:
            return
        uid = parts[1]
        self.post("join", (uid, socket))
        try:
            for msg in socket:
                if self.access.get(uid) != parts[2]:
                    break
                action, value = json.loads(msg)
                if action in ACTIONS:
                    self.post(action, value, uid)
        except (ConnectionClosed, ValueError, TypeError):
            pass
        finally:
            self.post("leave", (uid, socket))

    def post(self, key, value=None, uid=None):
        self.queue.put((key, value, uid))

    @property
    def teach(self):
        return self.page == "teach"

    def task(self):
        cm, pyr = self.target.goal()
        # Suppress round-off from frame and quaternion round trips in both cache keys.
        pyr = tuple(round(float(a), 9) for a in pyr)
        return Task(
            self.scene, self.side, pyr=pyr, offset=self.target.offset, limits=self.limits,
            jaw_overlap_m=MAX_JAW_OVERLAP_M,
            sim_single_arm=(
                getattr(self, "source", None) == "isaac"
                and self.isaac is not None and not self.dual and not self.teach
            ),
        ), cm

    def arm_start(self):
        # A frozen planner scene must not supply the other six angles of
        # a manual edit when the live arm is outside the planning profile.
        if self.robot_editor and self.link.latest:
            return np.array(self.link.latest.pose.q[SLICES[self.side]])
        return np.array(self.scene.start[SLICES[self.side]])

    def arm_goal(self):
        """Base edits on the selected endpoint, never an in-flight playback frame."""
        if self.pinned is not None:
            return self.pinned.copy(), "joint"
        if self.robot_editor and self.source == "frozen" and self.link.latest:
            return self.arm_start(), "start"
        free = (self.result or {}).get("free", [])
        if free and self.index < len(free):
            q = np.array(free[self.index])
            return (q[SLICES[self.side]] if self.dual else q), "ik"
        return self.arm_start(), "start"

    @property
    def robot_editor(self):
        return bool(self.sources and self.sources.current == "robot" and not self.teach)

    def joint_command(self):
        """Only explicit edits belong in a MoveJ. Never infer a second arm from IK."""
        if not self.robot_editor:
            return None
        q = self.target.manual_joints(self.side)
        if q is None:
            return None
        if not self.dual:
            return self.side, q
        other = "right" if self.side == "left" else "left"
        partner = self.partner.manual_joints(other)
        if partner is None:
            return None
        return "both", np.concatenate((q, partner) if self.side == "left" else (partner, q))

    def goal_controls(self):
        q, source = self.arm_goal()
        full = list(self.scene.start)
        full[SLICES[self.side]] = q
        # Slider spans are visual guides. Numeric MoveJ inputs may extend them.
        ranges = (
            self.limits.arm(self.side)
            if self.robot_editor
            else self.limits.dynamic(full)[:, SLICES[self.side]]
        )
        return {
            "degrees": np.rad2deg(q).tolist(),
            "source": source,
            "ranges": np.rad2deg(ranges).tolist(),
        }

    def edit_arm_goal(self, value):
        side, index, degrees = value
        if side != self.side or self.teach or self.dragging or self.program.preview or self.vision.inspect:
            raise ValueError("Workspace arm changed")
        if index == "ik":
            self.target.manual = None
            self.invalidate()
            return
        task, _ = self.task()
        if index == "start":
            q = self.arm_start()
        else:
            if type(index) is not int or not 0 <= index < 7:
                raise ValueError("Invalid target joint")
            q, _ = self.arm_goal()
            if self.robot_editor:
                if type(degrees) not in (float, int) or not np.isfinite(float(degrees)):
                    raise ValueError("Expected a finite angle")
                q[index] = np.deg2rad(float(degrees))
            else:
                full = list(self.scene.start)
                full[SLICES[side]] = q
                bounds = self.limits.dynamic(full)[:, SLICES[side]][:, index]
                q[index] = np.clip(np.deg2rad(finite(degrees, -361, 361)), *bounds)
        point, wrist = World(task, include_table=False).fk(q)
        self.target.bind_joints(side, q, point, wrist)
        self.invalidate()

    def invalidate(self, plan=False, allow_auto=True, preserve=False, *, defer=False):
        self.diagnostics.invalidate()
        if not plan and self.motion and self.motion.phase in ("sent", "stopped", "homed"):
            self.motion.reset()
        self.hold = None
        self.show_result = False
        self.view.tracking_trace(None)
        self.link.hold = None
        self.hover_ik = self.anchor_ik = self.inspector = None
        self.near_state = "idle"
        self.near_future = None
        self.near_rows = []
        if not plan:
            self.undo_target = None
        if not plan and not preserve:
            if self.robot_editor:
                self.pinned = self.target.manual_joints(self.side)
            else:
                self.pinned = None if self.teach else self.target.bound_joints(self.side, self.limits)
        self.program.preview = self.program.playing = False
        if not self.teach:
            self.program.reset(self.task()[0])
        elif self.before:
            self.program.reset(replace(self.task()[0], scene=self.before[0]))

        self.auto_due = (
            monotonic() + DELAY if self.auto and not self.teach and not plan and allow_auto else None
        )
        self.cancel.set()
        self.linear_due = self.linear_preview = None
        self.linear_ready = False
        self.cancel = Event()
        self.chart = None
        self.revision += 1
        revision = self.revision
        if self.pending:
            self.pending.cancel()
        self.playing = False
        self.route = None
        self.t = 0
        self.view.trace(None, None)
        self.index = 0
        cached = self.result if plan else None
        if cached and cached.get("replay"):
            cached = dict(cached, C=True, paths=cached["replay"])
        if not plan:
            self.result = None
        self.contact = ""
        task, cm = self.task()
        # The map samples the selected arm with its partner at the scene start.
        # Picking a sample still plans both targets together via solve_pair.
        self.survey.sync(task, cm, self.teach or defer, self.target.pyr if self.target.frame != "tool" else None)
        if defer:
            # Discard obsolete paths now. Solve once the new camera/gripper pose settles.
            self.auto_due = None
            self.previous = None
            self.status = "adjusting"
            return
        if self.teach:
            w = World(task)
            self.status = "clear" if w.valid(task.start) else "collision"
            self.contact = w.failure
            return
        other = "right" if self.side == "left" else "left"
        if self.planner in ("movep", "movel") and not self.dual and self.limits == CURRENT:
            self.pinned = None
            self.result = None
            self.status = "planning"
            if plan:
                self.auto_due = None
                method = "MoveL" if self.planner == "movel" else "MoveP"
                planner = self.movel if method == "MoveL" else self.movep
                self.pending = self.pool.submit(planner.solve, task, cm, self.percent, self.cancel, method)
                if method == "MoveP":
                    self.linear_due = monotonic() + .8
                self.pending.add_done_callback(lambda fut: self.post("done", (revision, fut)))
            elif allow_auto:
                self.auto_due = monotonic() + DELAY
            else:
                self.status = "idle"
            return
        self.planner = "studio"
        if self.robot_editor and (
            self.target.manual_joints(self.side) is not None
            or (self.dual and self.partner.manual_joints(other) is not None)
        ):
            # FK already updated the preview. Never enqueue IK, detours or a timed route.
            self.auto_due = None
            self.previous = None
            self.status = "joint_target"
            return
        self.status = "planning" if plan else "solving"
        tasks = pair_tasks(task, cm, self.partner) if self.dual else [(task, cm)]
        if self.dual:
            pins = (self.pinned, self.partner.bound_joints(other, self.limits))
            job = (solve_pair, tasks, plan, self.cancel, pins if self.side == "left" else pins[::-1])
        elif self.pinned is not None:
            job = (exact, task, cm, self.pinned, plan, self.cancel)
        else:
            job = (solve, task, cm, plan, cached, self.cancel, self.survey.folder)
        self.pending = self.pool.submit(reviewed, tasks, self.cancel, *job)
        self.pending.add_done_callback(lambda fut: self.post("done", (revision, fut)))

    def preview_linear(self, now):
        # Warm a separate, preview-only MoveL session while MoveP is slow.
        # Never install this route or change the selected execution method.
        if self.linear_due is not None and now >= self.linear_due:
            self.linear_due = None
            if self.status == "planning" and not self.pending.done():
                self.linear_preview = self.pool.submit(
                    self.movel.solve, *self.task(), self.percent, self.cancel, "MoveL"
                )
        if self.linear_preview is not None and self.linear_preview.done():
            preview, self.linear_preview = self.linear_preview, None
            if not preview.cancelled() and preview.exception() is None:
                self.linear_ready = preview.result()["status"] == "ok"
                return self.linear_ready
        return False

    def finish(self, revision, fut):
        if revision != self.revision:
            return
        try:
            result = fut.result()
        except Exception:
            logger.exception("Tron2 GUI solve failed")
            self.status = "failed"
            return
        if not self.dual and "scores" not in result:
            result["scores"] = (
                measure(self.task()[0], result["free"], self.cancel) if not self.cancel.is_set() else []
            )
        self.result = result
        self.status = result["status"]
        if self.status in ("endpoint_collision", "invalid_start"):
            self.contact = result.get("contact", "")
        if result["paths"]:
            path = result["trace"]
            if result.get("source") in ("MoveP", "MoveL"):
                task, cm = self.task()
                point, rotation = World(task).fk(path[-1])
                cosine = np.clip((np.trace(rotation.T @ task.goal) - 1) / 2, -1, 1)
                result["poseError"] = [float(np.linalg.norm(point - task.target(cm)) * 1000),
                                       float(np.degrees(np.arccos(cosine)))]
            self.route = result["route"].scaled(self.percent)
            self.t = float(self.route.duration)
            if self.dual:
                self.view.pair_trace(pair_tasks(*self.task(), self.partner), path)
            else:
                self.view.trace(self.task()[0], path)
            self.chart = self.route.chart(self.derivative)
        elif not self.plannable_preview():
            self.auto_due = None

    def plannable_preview(self):
        # Endpoint IK can succeed while the start overlaps a wrist proxy.
        # Only the full planning pass checks whether a path separates it.
        return self.status == "preview" or (
            self.status == "invalid_start" and (not self.dual or "base_Link" in self.contact)
            and bool(self.result and self.result.get("free"))
        )

    def tick_auto_plan(self, now):
        if self.auto_due is None or now < self.auto_due or self.dragging or self.status == "solving":
            return False
        # Consume the edit once, even if the full planner rejects every exit.
        self.auto_due = None
        if self.plannable_preview() or self.planner in ("movep", "movel"):
            self.invalidate(True)
            return True
        return False

    def load(self, q, openings, source):
        if not self.limits.accepts(q):
            raise ValueError("Pose outside active limits")
        self.scene = replace(self.scene, start=tuple(q), openings=tuple(openings))
        self.source = source
        self.invalidate()

    def trajectory_action(self, uid, payload):
        revision, percent, action, value = payload
        if (
            not self.route
            or revision != self.revision
            or self.percent != percent
            or self.program.preview
            or self.editors
            or self.teach
            or self.index
        ):
            raise ValueError("Stale trajectory")
        if action == "scale":
            route = self.route.scaled(value)
            if getattr(route, "mode", None) in ("MoveP", "MoveL"):
                self.percent = value
                self.invalidate()
                return
            self.playing = False
            self.t = self.t / self.route.duration * route.duration
            self.route = route
            self.percent = value
        elif action == "curve" and type(value) is int and 0 <= value <= 3:
            self.derivative = value
        elif action == "preview":
            self.t, self.speed, self.loop, self.playing = 0.0, 1.0, False, True
            return
        elif action == "export":
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    kind = self.result["paths"][0]["kind"]
                    try:
                        data = self.route.export(self.scene, self.side, kind)
                    except OverflowError:
                        self.notice = "longTrajectory"
                        return
                    client.send_file_download("TRON2-preview.json", data, save_immediately=True)
            return
        else:
            raise ValueError("Unknown trajectory action")
        self.chart = self.route.chart(self.derivative)

    def simulation_ready(self, uid):
        return bool(
            self.offline
            and not self.link.owner
            and not self.execution
            and self.route
            and self.route.duration <= 600
            and self.status == "ok"
            and self.index == 0
            and not self.dragging
            and not self.teach
            and not self.program.preview
            and not self.editors
            and not self.vision.inspect
            and self.inspector is None
            and not self.stop.is_set()
            and uid in self.peers
            and uid in self.access
            and len(self.peers) == len(self.access) == 1
        )

    def simulate(self, uid, payload):
        action, revision, percent = payload
        if not self.offline or uid not in self.peers or uid not in self.access:
            raise ValueError("Offline simulations only")
        if action == "stop":
            if self.execution:
                self.execution.cancel.set()
            return
        if action == "release":
            if self.hold and self.hold[0] == uid:
                self.hold = None
            return
        if revision != self.revision or percent != self.percent:
            raise ValueError("Expired simulation request")
        if self.execution:
            run = self.execution
            if uid == run.owner and action in ("drop", "stall") and not run.fault:
                run.fault = action
                getattr(run, action).set()
            return
        if action == "log" and self.last_run:
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    client.send_file_download(
                        "TRON2-tracking.json", self.last_run.export(), save_immediately=True
                    )
            return
        if self.show_result and action in ("dismiss", "replan"):
            if action == "replan":
                if (
                    self.last_run.status == "invalid"
                    or not self.last_run.frame
                    or not self.last_run.frame.stable
                ):
                    raise ValueError("Unconfirmed simulation position")
                self.invalidate(plan=True, preserve=True)
            else:
                self.show_result = False
                self.view.tracking_trace(None)
            return
        if not self.simulation_ready(uid):
            self.hold = None
            self.notice = "simUnavailable"
            return
        if action == "press":
            self.playing = False
            self.hold = (uid, self.route, monotonic())
            return
        hold, self.hold = self.hold, None
        if (
            action != "start"
            or not hold
            or hold[0] != uid
            or hold[1] is not self.route
            or not 1.5 <= monotonic() - hold[2] <= 4
        ):
            self.notice = "simExpired"
            return
        task, cm = self.task()
        tasks = pair_tasks(task, cm, self.partner) if self.dual else [(task, cm)]

        def present():
            return (
                not self.stop.is_set()
                and uid in self.access
                and uid in self.peers
                and len(self.access) == len(self.peers) == 1
            )

        self.execution = Run(uid, self.route, tasks, self.result["paths"][0]["kind"], self.post, present)
        self.t = 0.0
        self.playing = False
        self.show_result = False
        self.view.tracking_trace(None)
        self.execution.thread.start()

    def tracked(self, run, frame, points, wall):
        if run is not self.execution:
            return
        done = run.update(frame, points, wall)
        self.t = frame.time if frame else 0.0
        if done:
            self.execution = None
            self.last_run = run
            self.previous = None
            try:
                if not frame or not frame.stable:
                    raise ValueError("Unconfirmed simulation position")
                self.scene = replace(self.scene, start=planning_start(run.measured, self.limits))
                self.source = "simulated"
            except ValueError:
                run.status = "invalid"
            # Retain the requested goal. Only a fresh plan can be confirmed again.
            self.invalidate(allow_auto=False, preserve=True)
            self.show_result = True
        self.view.tracking_trace(run.trail)

    def sync(self):
        f = self.link.latest
        if not (f and f.fresh() and self.link.stable and not self.teach and not self.link.busy):
            return
        if not f.verified or self.limits != CURRENT:
            return
        try:
            start = planning_start(f.pose.q, CURRENT)
        except ValueError:
            if self.status == "joint_target":
                # Keep the manual target editable if only the planning start is out of bounds.
                self.source = "frozen"
                return
            if self.source == "feedback" or self.status in ("syncing", "adjusting"):
                self.source = "frozen"
                self.invalidate(defer=True)
                self.status = "invalid_start"
            return
        planned = Pose(start, f.pose.claws)
        if self.source != "feedback" or not near(planned, Pose(self.scene.start, self.scene.openings)):
            self.load(start, f.pose.claws, "feedback")

    def enter(self):
        if self.teach:
            return
        self.before = (self.scene, self.source, self.side, self.limits, self.result, self.index, self.pinned)
        free = (self.result or {}).get("free")
        q = list(self.scene.start)
        if free:
            q[SLICES[self.side]] = free[self.index]
        elif self.status == "joint_target" and self.pinned is not None:
            q[SLICES[self.side]] = self.pinned
            if not self.limits.accepts(q):
                self.notice = "teachLimits"
                return
        self.page = "teach"
        self.dirty = False
        self.dragging = False
        self.load(q, self.scene.openings, "ik" if free else self.source)

    def leave(self, update):
        draft = self.scene
        start, source, side, limits, result, index, pin = self.before
        self.page = "workspace"
        self.before = None
        self.dragging = False
        self.scene, self.source = start, source
        if not self.limits.accepts(start.start):
            self.scene = replace(start, start=self.limits.project(start.start))
            self.source = "edited"
        if update or self.dirty or side != self.side:
            from copy import deepcopy

            self.previous_target = deepcopy(self.target)
            task = replace(self.task()[0], scene=draft)
            point, rot = World(task).fk(task.start)
            self.target.tool = Rotation.from_matrix(rot) * SDK_FROM_TOOL
            self.target.tcp = point - self.target.shift
            self.target.reference(self.target.frame)
            self.pinned = task.start.copy()
            self.previous = (start, source, side, limits, result, index, pin)
            self.invalidate(preserve=True)
        else:
            self.pinned = pin
            self.invalidate(preserve=True)
            if limits == self.limits and result and result.get("paths") and not index:
                self.restore_result(result)
        self.sync()

    def restore_result(self, result):
        from concurrent.futures import Future

        if self.planner in ("movep", "movel") or result and result.get("source") in ("MoveP", "MoveL"):
            self.invalidate()
            return
        self.cancel.set()
        self.revision += 1
        self.auto_due = None
        ready = Future()
        ready.set_result(result)
        self.finish(self.revision, ready)

    def capture(self, kind, param):
        scene = self.scene
        task, cm = self.task()
        if kind == "joint":
            values = tuple(task.start)
            if not self.teach:
                values = tuple(self.result["free"][self.index])
        elif kind in ("linear", "free"):
            if self.teach:
                from .target import angles

                point, rot = World(task).fk(task.start)
                cm = (point - [0, 0, scene.height]) * 100
                pyr = angles(Rotation.from_matrix(rot) * SDK_FROM_TOOL)
            else:
                pyr = task.pyr
            values = (*cm, *pyr)
        elif kind == "head":
            values = scene.start[14:]
        elif kind == "gripper":
            values = (finite(param, 0, 100),)
        elif kind == "wait":
            values = (finite(param, 0.1, 600),)
        else:
            raise ValueError
        return Step(kind, self.side, values, task.offset)

    def program_action(self, v):
        p = self.program
        op, *args = v
        if op == "plan":
            p.plan(self.pool, self.post)
        elif op == "stop":
            p.preview = p.playing = False
            if p.pending:
                p.invalidate(len(p.clips))
        elif op in ("play", "seek", "goto") and p.clips:
            self.playing = False
            if op == "play":
                if p.error or p.pending or len(p.steps) != len(p.clips):
                    raise ValueError
                if p.time >= p.length:
                    p.time = 0
                p.playing = not p.playing
            elif op == "seek":
                p.time = finite(args[0], 0, 1) * p.length
                p.playing = False
            else:
                i = int(finite(args[0], 0, len(p.clips) - 1))
                p.time = sum(c.length for c in p.clips[: i + 1])
                p.playing = False
            p.preview = True
            self.link.hold = None
        elif op in ("insert", "replace"):
            i, kind, param = args
            p.edit(op, i, self.capture(kind, param))
        elif op == "demo":
            if self.link.owner or self.teach:
                raise ValueError
            self.limits = CURRENT
            self.side = "left"
            self.selected = 0
            self.target = Target(self.scene.height)
            self.load(READY, (50.0, 50.0), "ready")
            p.steps = demo()
            p.invalidate(0)
            p.plan(self.pool, self.post)
        elif op == "edit":
            rev, index, values, offset = args
            if rev != p.revision:
                raise ValueError
            p.edit("replace", index, replace(p.steps[index], values=tuple(values), offset=offset))
        elif op == "import":
            (raw,) = args
            if not isinstance(raw, list) or not 0 < len(raw) <= MAX_STEPS:
                raise ValueError
            steps = [Step(row["kind"], row["side"], tuple(row["values"]), row["offset"]) for row in raw]
            p.steps = steps
            p.invalidate(0)
        elif op in ("delete", "copy", "move"):
            p.edit(op, *args)
        else:
            raise ValueError

    def can_search(self):
        return (
            self.offline
            and not self.link.owner
            and not self.teach
            and not self.dual
            and not self.editors
            and not self.program.preview
            and not self.vision.views
            and not self.dragging
            and self.pinned is None
            and self.planner == "studio"
            and self.status in FAILURES
        )

    def nearby_action(self, v):
        rev, action = v
        if rev != self.revision:
            return
        if (
            action == "undo"
            and self.undo_target
            and not self.link.owner
            and not self.teach
            and not self.dual
            and not self.editors
        ):
            self.target = self.undo_target
            self.invalidate()
            return
        if not self.can_search():
            return
        if action == "search" and not self.near_future:
            self.near_state = "searching"
            self.near_rows = []
            self.near_future = self.pool.submit(search_nearby, *self.task(), self.cancel)
            self.near_future.add_done_callback(lambda f: self.post("alternatives", (rev, f)))
        elif action == "cancel" and self.near_future:
            self.cancel.set()
            self.cancel = Event()
            self.near_future = None
            self.near_state = "idle"
        elif type(action) is int and 0 <= action < len(self.near_rows):
            original = deepcopy(self.target)
            move_grasp(self.target, self.near_rows[action])
            self.invalidate()
            self.undo_target = original

    def inspect_ik(self, uid, v):
        rev, hover, anchor = v
        if hover is None and anchor is None and self.inspector == uid and rev == self.revision:
            self.hover_ik = self.anchor_ik = self.inspector = None
            return
        if (
            rev != self.revision
            or self.dual
            or self.teach
            or not self.result
            or self.link.owner
            or self.program.preview
            or self.vision.views
            or self.status == "planning"
        ):
            return
        if self.inspector is not None and uid != self.inspector:
            return
        for index in (hover, anchor):
            if index is not None and (type(index) is not int or not 0 <= index < len(self.result["free"])):
                raise ValueError
        self.inspector = uid if hover is not None or anchor is not None else None
        if self.inspector is not None:
            self.playing = False
        self.hover_ik, self.anchor_ik = hover, anchor

    def close_monitor(self, reason):
        self.diagnostics.complete(self, "interrupted")
        self.diagnostics.invalidate()
        if self.motion:
            self.motion.disconnect()
        self.link.close(reason)
        if self.sources:
            self.sources.quick, self.sources.preset = {}, None
            self.sources.ticket += 1
            self.sources.fit_status = "idle"
        if self.source == "feedback":
            self.source = "frozen"

    def diagnostic_action(self, uid, action):
        link = self.link
        if link.demo or uid not in self.access or uid not in self.peers:
            raise ValueError
        if action == "export" and self.diagnostics.report:
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    client.send_file_download(
                        "TRON2-read-only.json", self.diagnostics.export(), save_immediately=True
                    )
            return
        if uid != link.owner or not link.latest:
            raise ValueError
        if action == "prefix":
            from .trial_plan import encode, fingerprint, proposal

            check = self.diagnostics.preflight(self)
            if check["status"] != "checked" or self.dual or len(self.peers) != 1:
                raise ValueError("Require fresh reviewed single-arm start")
            plan = proposal(*self.task(), self.route, link.args.robot_id)
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    client.send_file_download(
                        f"TRON2-{fingerprint(plan)}.json", encode(plan), save_immediately=True
                    )
            return
        if action == "start":
            self.diagnostics.start()
        elif action == "cancel":
            self.diagnostics.complete(self, "cancelled")
        elif action == "review":
            self.diagnostics.invalidate()
            self.diagnostics.request(self)
        else:
            raise ValueError

    def apply(self, key, v, uid):
        # Keep edits separate from motion, undoing a drag as one gesture.
        if not hasattr(self, "edits") or self.teach or key not in (
            "pose", "offset", "reset", "pick", "sample", "drag", "align", "vision", "frame", "pivot"
        ) or (key == "vision" and v[0] not in ("surface", "use")):
            return self._apply(key, v, uid)
        h = self.edits[self.side]
        if key == "drag" and v[0] == "start":
            self.camera_before_drag = deepcopy(self.target), h.anchor
        before = getattr(self, "camera_before_drag", None) if key == "drag" else (deepcopy(self.target), h.anchor)
        self._apply(key, v, uid)
        if before and (key != "drag" or v[0] == "end") and (
            camera_edit.signature(self.target) != camera_edit.signature(before[0])
        ):
            h.record(before, (key, v[0] if key == "pose" else None) if key in ("pose","offset") else None)
            if key in ("reset", "pick", "sample", "align", "vision"):
                h.anchor = None

    def _apply(self, key, v, uid):
        if key == "view" and isinstance(v, list) and len(v) == 2 and v[0] == "overhead":
            if uid in self.peers and v[1] is True:
                self.overhead_clients.add(uid)
            else:
                self.overhead_clients.discard(uid)
            return
        if key == "view" and isinstance(v, list) and len(v) == 2 and v[0] == "height":
            self.survey.view.viewport_heights[uid] = finite(v[1], 1, 20000)
            return
        if key == "_cloud":
            with self.server.atomic():
                self.vision.finish_cloud(v)
            return
        link = self.link
        p = self.program
        sources = getattr(self, "sources", None)
        if sources:
            if key == "device":
                sources.action(self, uid, v)
                return
            if key in ("quickControl", "isaac", "link", "robotPath", "simulate"):
                return
            if key == "_fit":
                sources.fitted(self, *v)
                return
            if key == "_axes":
                epoch, serial, error = v
                if epoch == link.epoch and serial == sources.quick_id:
                    sources.quick = {}
                    sources.quick_error = error
                    self.source = "frozen"
                return
            if key == "_rgb":
                if link.latest:
                    self.vision.openings = link.latest.pose.claws
                with self.server.atomic():
                    self.vision.targets = [self.target.grasp]
                    if self.dual:
                        self.vision.targets.append(self.partner.grasp)
                    self.vision.table = self.scene.height if self.scene.table_enabled else None
                    self.vision.accept_live(v)
                if v == self.vision.epoch:
                    sources.sample(self)
                return
            if key == "vision" and v[0] == "start" and sources.current == "none":
                return
            if key == "vision" and v[0] == "start" and sources.current == "robot":
                if sources.has_camera:
                    self.vision.start_live()
                return
            if key == "viewerLeft" and link.owner == v:
                other = next((k for k in self.peers if k != v and k in self.access), None)
                if other:
                    link.owner = other
                    return
        if key == "quickControl":
            if self.isaac:
                self.isaac.adjust(self, v)
            return
        if self.isaac:
            if key == "isaac":
                self.isaac.action(self, v)
                return
            if key in ("link", "simulate"):
                return
            if self.isaac.busy and key not in (
                "view",
                "layer",
                "vision",
                "join",
                "leave",
                "viewerLeft",
                "done",
                "progress",
                "compiled",
            ):
                return
            if key == "vision" and v[0] == "start":
                self.vision.close()
                self.vision.status = "loading"
                return
        if key == "viewerLeft":
            if link.owner == v:
                self.close_monitor("uncertain" if link.busy else "lost")
            return
        if key == "presetPlanned":
            if self.motion and self.motion.pending and self.motion.pending[0] is v:
                self.motion.planned(self, v)
                if sources and sources.preset:
                    sources.dispatch(self)
            return
        if key == "pathFinished":
            if self.motion and v[0] == link.epoch:
                self.motion.finished(self, *v)
                if sources:
                    sources.preset = None
            return
        if key == "robotPath":
            if self.motion:
                self.motion.action(self, uid, v)
            return
        if key == "tracked":
            self.tracked(*v)
            return
        if key == "simulate":
            self.simulate(uid, v)
            return
        if getattr(self, "execution", None):
            if key not in ("join", "leave", "progress", "compiled", "view", "layer"):
                return
            if key == "join" or (key == "leave" and v[0] == self.execution.owner):
                self.execution.cancel.set()
        if getattr(self, "hold", None) and key not in ("progress", "compiled", "view", "layer"):
            self.hold = None
        if link.busy and key not in (
            "join",
            "leave",
            "feedback",
            "fault",
            "progress",
            "compiled",
            "view",
            "link",
        ):
            return
        if not sources and uid and link.owner and uid != link.owner and key not in ("view", "link"):
            return
        if key == "alternatives":
            rev, future = v
            if rev == self.revision and future is self.near_future:
                self.near_future = None
                try:
                    self.near_rows = future.result()
                    self.near_state = "ready"
                except Exception:
                    logger.exception("Alternative pose search failed")
                    self.near_state = "failed"
            return
        if key == "cameraEdit":
            camera_edit.edit(self, v)
            return
        if key == "nearby":
            self.nearby_action(v)
            return
        if key == "inspectIK":
            self.inspect_ik(uid, v)
            return
        if key == "images":
            with self.server.atomic():
                self.vision.accept(*v)
            return
        if key == "vision":
            cmd, value = v
            if cmd == "start":
                self.playing = self.program.preview = self.program.playing = False
            if cmd == "surface":
                if self.teach or p.preview or self.dragging or self.isaac and self.isaac.busy:
                    raise ValueError
                source, serial, x, y, side = value
                if side != self.side:
                    raise ValueError
                client = self.server.get_clients().get(int(uid))
                if client is None:
                    return
                try:
                    point = self.vision.surface(client.camera, source, serial, x, y)
                    if not np.isfinite(point).all():
                        raise ValueError
                except ValueError:
                    self.notice = "noSurface"
                    return
                self.vision.inspect = False
                self.target.tcp = point - self.target.shift
                self.invalidate()
                self.notice = "surfaceSet"
                return
            if cmd == "use":
                if self.teach or self.vision.point is None or self.link.capable and not self.link.demo:
                    raise ValueError
                self.vision.inspect = False
                self.target.tcp = self.vision.point - self.target.shift
                self.invalidate()
            else:
                try:
                    with self.server.atomic():
                        self.vision.action(cmd, value)
                except ValueError:
                    self.notice = "depth" if cmd == "pick" else "invalid"
            return
        if (
            self.vision.inspect
            and self.vision.pose
            and key in ("pick", "jointPick", "drag", "sample", "play", "seek", "corner")
        ):
            return
        if key == "project":
            if self.teach or not self.offline or link.owner or self.editors or p.preview:
                raise ValueError
            for user in self.server.get_clients().values():
                if str(user.client_id) == uid:
                    try:
                        if v == "save":
                            user.send_file_download(
                                "TRON2-scene.json", project.save(self, user), save_immediately=True
                            )
                        else:
                            project.restore(self, v, user)
                            self.notice = "loaded"
                    except (RuntimeError, ValueError, TypeError, IndexError, KeyError, AttributeError):
                        self.notice = "project"
            return
        if key == "obstacle":
            if self.teach or link.owner or p.preview:
                raise ValueError
            try:
                with self.server.atomic():
                    scene = self.scenery.action(self.task()[0], v)
            except (ValueError, RuntimeError):
                self.notice = "geometry"
                return
            if scene != self.scene:
                self.scene = scene
                self.previous = None
                self.invalidate()
            return
        if key == "planner":
            if self.teach or self.dual or v not in ("studio", "movep", "movel"):
                raise ValueError
            if v in ("movep", "movel") and (not self.movep or self.limits != CURRENT):
                raise ValueError
            if v != self.planner:
                self.planner = v
                self.previous = None
                self.target.manual = None
                self.invalidate(plan=v in ("movep", "movel"))
            return
        if key == "dual":
            if self.teach or (link.owner and not sources) or self.editors:
                raise ValueError
            self.dual = not self.dual
            self.previous = None
            if self.dual:
                self.partner = Target(self.scene.height)
                if self.side == "left":
                    self.partner.tcp[1] *= -1
            self.dragging = False
            self.invalidate()
            return
        if self.dual and key in (
            "page",
            "adopt",
            "restore",
            "program",
            "link",
            "pinIK",
        ):
            if key == "page" and v == "workspace":
                return
            raise ValueError
        if key == "pinIK" and not self.teach and self.result:
            revision, i = v
            if revision != self.revision or type(i) != int or not 0 <= i < len(self.result["free"]):
                raise ValueError
            self.pinned = np.array(self.result["free"][i])
            self.invalidate(plan=True, preserve=True)
            return
        if key == "diagnostics":
            self.diagnostic_action(uid, v)
            return
        if key == "reviewed":
            self.diagnostics.finish(v)
            return
        if key == "feedback":
            if link.accept(*v):
                if sources and sources.quick:
                    return
                if self.motion:
                    if self.motion.phase == "running":
                        return
                    if self.motion.phase == "syncing":
                        if not (link.stable and link.latest.verified):
                            return
                        link.busy = False
                self.sync()
                if self.motion and self.motion.phase == "syncing":
                    self.motion.synced(self)
                if not link.demo:
                    d = self.diagnostics
                    d.observe(link.latest, link.stable)
                    d.request(self)
                    if d.rows is not None and d.progress >= 1:
                        d.complete(self, "complete")
            return
        if key == "fault":
            if v == link.epoch:
                self.close_monitor("uncertain" if link.busy else "lost")
            return
        if key == "link":
            if uid not in self.peers or uid not in self.access:
                return
            if (
                v == "connect"
                and not self.teach
                and self.limits == CURRENT
                and len(self.peers) == 1
                and not self.editors
                and not self.scene.obstacles
            ):
                link.connect(uid, self.scene)
                self.diagnostics.reset()
            elif v == "disconnect" and uid == link.owner:
                self.close_monitor("uncertain" if link.busy else "idle")
            else:
                raise ValueError("Only connect and disconnect are supported")
            return
        if key == "trajectory":
            self.trajectory_action(uid, v)
            return
        if key == "compiled":
            p.finish(*v)
            return
        if key == "program":
            if v == ["open"]:
                self.editors.add(uid)
                link.hold = None
                link.control = False
                self.playing = False
                return
            if v == ["close"]:
                self.editors.discard(uid)
                p.preview = p.playing = False
                return
            self.program_action(v)
            return
        if p.preview and key in ("pick", "sample", "jointPick", "drag"):
            return
        if key == "cancel":
            p.preview = p.playing = False
            link.hold = None
        if key == "play" or key == "seek":
            p.preview = p.playing = False
            link.hold = None
        if link.owner and (
            key in ("profile", "custom", "asStart", "restore")
            or (not self.teach and (key == "claw" or key == "reset" and v != "goal"))
        ):
            raise ValueError
        if (key == "page" and v == "teach") or key == "adopt":
            self.enter()
            return
        if self.teach:
            if key == "reset" and v == "detour" and link.owner:
                raise ValueError
            if (key == "page" and v == "workspace") or key == "align":
                self.leave(key == "align")
                return
            if key == "asStart":
                self.before = None
                self.page = "workspace"
                self.source = "edited"
                self.invalidate()
                return
            if key in ("joint", "claw", "reset", "profile", "custom"):
                self.dirty = True
        if key == "restore" and self.previous and not self.teach:
            start, source, side, limits, result, index, pin = self.previous
            self.previous = None
            self.scene, self.source, self.side, self.limits, self.pinned = start, source, side, limits, pin
            self.target = self.previous_target
            self.selected = 0 if side == "left" else 7
            self.invalidate(preserve=True)
            if result and result.get("paths") and not index:
                self.restore_result(result)
            return
        t = self.target
        if key == "join":
            self.peers[v[0]] = v[1]
            if not sources and len(self.peers) > 1 and link.owner:
                self.close_monitor("uncertain" if link.busy else "lost")
        elif key == "leave":
            if self.peers.get(v[0]) is v[1]:
                self.peers.pop(v[0])
                self.overhead_clients.discard(v[0])
                if self.inspector == v[0]:
                    self.hover_ik = self.anchor_ik = self.inspector = None
                self.editors.discard(v[0])
                self.delivered.pop(v[0], None)
                if not self.peers:
                    if not self.isaac:
                        self.vision.close()
                    if sources and link.owner:
                        self.close_monitor("idle")
                    self.playing = self.program.preview = self.program.playing = False
                if link.owner == v[0]:
                    if sources and self.peers:
                        link.owner = next(iter(self.peers))
                    else:
                        self.close_monitor("uncertain" if link.busy else "idle")
        elif key == "done":
            self.finish(*v)
        elif key == "progress":
            self.survey.progress(*v)
        elif key == "scan" and v == ["detour", ""] and not self.teach:
            j = self.survey.job
            if j:
                ids = np.flatnonzero(j.rows[0] & DETOUR)
                if len(ids):
                    cm = self.task()[1]
                    index = np.flatnonzero(np.all(np.isclose(j.layout.points(ids), cm), axis=1))
                    next_id = ids[(index[0] + 1) % len(ids)] if len(index) else ids[0]
                    self.apply("sample", (j, j.layout.points(next_id)), uid)
        elif key == "scan" and not self.teach:
            if not isinstance(v, list) or len(v) != 2:
                raise ValueError
            self.survey.action(*v, uid)
            task, cm = self.task()
            self.survey.sync(task, cm, self.teach, self.target.pyr if self.target.frame != "tool" else None)
        elif key == "corner" and not self.teach:
            task, cm = self.task()
            self.survey.edit_corner(*v, task)
            self.survey.sync(task, cm, False, self.target.pyr if self.target.frame != "tool" else None)
        elif key == "sample" and not self.teach:
            job, point = v
            if self.survey.job is job:
                if job.layout.yaw:
                    job.select(point)
                    return
                # Both grids refer to the grasp point, even when the selected
                # rotation pivot is SDK TCP.
                t.tcp = job.task.target(point) - t.shift
                self.invalidate()
        elif key == "view":
            if v in ("closeGoal", "closeHand", "graspTop", "graspSide", "toolView"):
                client = self.server.get_clients().get(int(uid))
                if client is None:
                    return
                hand = None
                if v == "closeHand":
                    pose = self.isaac.pose if self.isaac else link.latest.pose if link.latest else None
                    q = pose.q if pose is not None else self.scene.start
                    task, _ = self.task()
                    hand, _ = World(task, include_table=False).fk(q[SLICES[self.side]])
                with self.server.atomic():
                    self.view.closeup(client.camera, v, t, hand)
            elif v in ("home", "focus", "top", "side", "front"):
                for client in self.server.get_clients().values():
                    if str(client.client_id) == uid:
                        self.view.camera(client.camera, v, t)
        elif key == "layer" and v in self.view.layers:
            self.view.layers[v] = not self.view.layers[v]
        elif key in CHOICES and v in CHOICES[key]:
            if getattr(self, key) == v:
                return
            setattr(self, key, v)
            if key == "mode":
                return
            if key == "side":
                if self.dual:
                    self.target, self.partner = self.partner, self.target
                self.selected = 0 if v == "left" else 7
            self.dragging = False
            self.invalidate()
        elif key == "jointPick":
            self.selected = v
            if v < 14:
                self.apply("side", "left" if v < 7 else "right", uid)
                self.selected = v
        elif key == "profile" or key == "custom":
            custom = Limits.custom(*v) if key == "custom" else self.custom
            options = dict(PROFILES, custom=custom)
            limit = options["custom" if key == "custom" else v]
            self.limits = limit
            self.custom = custom
            if not limit.accepts(self.scene.start):
                self.notice = "projected"
                self.source = "edited"
                self.scene = replace(self.scene, start=limit.project(self.scene.start))
            self.invalidate()
        elif key == "reset" and v == "detour":
            self.dual = False
            self.limits = CURRENT
            self.side = "left"
            self.selected = 0
            self.page = "workspace"
            self.before = None
            self.target = Target(self.scene.height)
            self.target.edit([0, -10, 10, 45, 0, 0])
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    client.camera.position = (-0.94, -0.87, 0.04)
                    client.camera.look_at = (0.06, 0, -0.32)
                    client.camera.up_direction = (0, 0, 1)
            self.load(READY, (50.0, 50.0), "ready")
        elif key == "reset":
            if v == "ready":
                self.load(READY, (50.0, 50.0), v)
            elif v == "zero":
                self.load((0.0,) * 14 + tuple(self.scene.start[14:]), self.scene.openings, v)
            elif v == "park":
                self.load((*PARK_RAD, 0.0, 0.0), (50.0, 50.0), v)
            elif v == "snapshot" and self.record:
                self.load(self.record.pose.q, self.record.pose.claws, v)
            elif v == "goal":
                self.target = Target(self.scene.height)
                if self.side == "right":
                    self.target.tcp[1] *= -1
                self.invalidate()
        elif key == "claw":
            i, opening = v
            if type(i) is not int or i not in (0, 1):
                raise ValueError
            ops = list(self.scene.openings)
            ops[i] = finite(opening, 0, 100)
            self.load(self.scene.start, ops, "edited")
        elif key == "goalJoint":
            self.planner = "studio"
            self.edit_arm_goal(v)
        elif key == "joint" and self.teach:
            i, angle = v
            if type(i) is not int or not 0 <= i < 16:
                raise ValueError
            q = list(self.scene.start)
            q[i] = np.clip(np.deg2rad(finite(angle, -361, 361)), *self.limits.dynamic(q)[:, i])
            self.selected = i
            if i < 14:
                self.side = "left" if i < 7 else "right"
            self.load(q, self.scene.openings, "edited")
        elif key == "align":
            task, _ = self.task()
            if v == "wristExit":
                if self.dual or self.teach or self.dragging or self.vision.inspect or p.preview:
                    return
                probe = World(replace(task, sim_single_arm=False))
                exit_q = probe.wrist_exit()
                if exit_q is None:
                    self.notice = "noWristExit"
                    return
                # Keep an exact IK branch for the preview, not an explicit MoveJ edit.
                self.planner = "studio"
                t.manual = None
                point, rot = probe.fk(exit_q)
                t.tool = Rotation.from_matrix(rot) * SDK_FROM_TOOL
                t.tcp = point - t.shift
                t.reference(t.frame)
                self.pinned = exit_q
                self.invalidate(plan=True, preserve=True)
                return
            park = v == "park"
            if park and (self.dual or self.vision.inspect or p.preview):
                return
            q = PARK_RAD[SLICES[self.side]] if park else task.start
            point, rot = World(task).fk(q)
            t.tool = Rotation.from_matrix(rot) * SDK_FROM_TOOL
            t.tcp = point - t.shift
            if park:
                # Aim the selected gripper only. The independent two-arm
                # preset action owns simulation execution.
                t.pivot = "grasp"
                t.reference("table")
                for client in self.server.get_clients().values():
                    if str(client.client_id) == uid:
                        sign = 1 if self.side == "left" else -1
                        client.camera.position = point + [0.32, sign * 0.82, 0.05]
                        client.camera.look_at = point + [0, 0, 0.15]
                        client.camera.up_direction = (0, 0, 1)
            else:
                t.reference(t.frame)
            self.page = "workspace"
            self.invalidate()
        elif self.teach:
            return
        elif key == "pivot" and v in ("grasp", "tcp"):
            t.pivot = v
        elif key == "frame" and v in ("base", "tool", "table"):
            t.reference(v)
        elif key == "drag":
            phase, point, wxyz = v
            if phase == "start":
                self.gesture = (t.point.copy(), t.tool)
                self.dragging = True
            elif self.dragging:
                self.dragging = phase != "end"
                t.drag(point, Rotation.from_quat(wxyz, scalar_first=True))
                self.invalidate()
        elif key == "speed" and v in (0.25, 0.5, 1, 1.5, 2, 4):
            self.speed = float(v)
        elif key == "loop":
            self.loop = not self.loop
        elif key == "jump" and self.route and v in (-2, -1, 1, 2):
            self.playing = False
            times = self.route.times
            if abs(v) == 1:
                self.t = float(np.clip(self.t + v / 30, 0, times[-1]))
            elif v == 2:
                self.t = next((float(x) for x in times if x > self.t + 1e-6), float(times[-1]))
            else:
                self.t = next((float(x) for x in reversed(times) if x < self.t - 1e-6), 0.0)
        elif key == "cancel":
            self.auto_due = None
            if self.dragging and self.gesture:
                t.drag(*self.gesture)
                self.dragging = False
                self.invalidate()
            elif self.status == "planning":
                self.invalidate(allow_auto=False)
            self.playing = False
        elif key == "pick":
            point = t.point.copy()
            point[:2] = v
            t.place(point)
            self.invalidate()
        elif key == "offset":
            t.retip(finite(v, -1000, 1000))
            self.invalidate()
        elif key == "pose":
            i, value = v
            if type(i) is not int or not 0 <= i < 6:
                raise ValueError
            values = t.coordinates()
            values[i] = finite(value, -1000, 1000)
            t.edit(values)
            self.invalidate()
        elif key == "solution" and self.result and self.result["free"]:
            self.auto_due = None
            if self.status == "planning":
                self.cancel.set()
                self.revision += 1
                self.status = "preview"
            self.index = int(finite(v, 0, len(self.result["free"]) - 1))
            self.playing = False
            if self.route and self.index != 0:
                self.view.trace(None, None)
                self.route = None
                self.chart = None
                self.t = 0
                self.status = "preview"
        elif key == "plan" and self.result and self.result["B"]:
            self.invalidate(True)
        elif self.route and key == "seek":
            self.index = 0
            self.playing = False
            self.t = finite(v, 0, 1) * self.route.duration
        elif self.route and key == "play":
            self.index = 0
            self.playing = not self.playing
            if self.t >= self.route.duration:
                self.t = 0

    def state(self):
        t = self.target
        r = self.result or {}
        q = self.scene.start
        free = r.get("free", [])
        show = free[self.index] if free else None
        duration = 0
        if self.route:
            duration = self.route.duration
            if self.index == 0:
                show = self.route.sample(self.t)[0]
        with self.server.atomic():
            task, cm = self.task()
            scan = self.survey.state(task)
            feedback = self.link.latest
            if self.execution:
                feedback = None
            simulated = Pose(self.execution.measured, self.scene.openings) if self.execution else None
            if self.isaac:
                simulated = self.isaac.pose
            self.view.context(
                self.scene, self.side, self.teach, self.selected, feedback.pose if feedback else simulated
            )
            observing = self.vision.inspect and self.vision.pose is not None
            self.view.target(
                t,
                self.side,
                self.teach or self.program.preview or observing,
                "hide" if self.execution else self.mode,
                self.dragging,
            )
            for handle in self.survey.view.parts:
                handle.visible = not self.program.preview and not observing and not self.execution
            comparing = bool(
                self.inspector is not None
                and free
                and not (
                    self.dual
                    or self.teach
                    or self.program.preview
                    or observing
                    or self.link.owner
                    or self.playing
                )
            )
            active = self.hover_ik if comparing and self.hover_ik is not None else self.index
            if comparing:
                show = free[active]
            ghost = free[self.anchor_ik] if comparing and self.anchor_ik not in (None, active) else None
            self.view.overlay(self.scene, self.side, ghost)
            if observing:
                self.view.replay((*self.vision.pose, *self.scene.openings), False)
                self.view.axis.visible = False
            elif self.program.preview:
                self.view.replay(self.program.locate()[1], feedback is not None)
                self.view.axis.visible = False
            elif self.dual:
                if show is None and (t.manual is not None or self.partner.manual is not None):
                    # Keep the edited posture visible even when it collides.
                    show = np.array(self.scene.start[:14])
                    for side, goal in (
                        (self.side, t),
                        ("right" if self.side == "left" else "left", self.partner),
                    ):
                        if goal.manual is not None:
                            show[SLICES[side]] = goal.manual[1]
                self.view.show_pair(
                    self.scene, self.side, self.partner, show, bool(self.route and self.t < duration)
                )
            elif self.teach and (feedback or self.isaac):
                self.view.show_full((*self.scene.start, *self.scene.openings))
            else:
                if show is None and self.pinned is not None and not self.teach:
                    show = self.pinned
                self.view.show_ik(self.scene, self.side, show, bool(self.route and self.t < duration))
            if self.show_result and not comparing and not self.program.preview:
                # Keep the settled robot visible until a new preview is requested.
                self.view.blue.visible = False
            if self.view.path is not None:
                self.view.path.visible = not self.program.preview and not observing and not comparing

        def bounds(profile):
            return [
                *np.rad2deg([profile.lower, profile.upper]).tolist(),
                None if profile.wrist is None else np.rad2deg(profile.wrist),
            ]

        motion = self.motion.state(self) if self.motion else None
        return {
            "sources": self.sources.state(self) if self.sources else None,
            "hardware": self.sources.control(self, motion) if self.sources else None,
            "simulation": {
                "available": not self.sources
                and self.offline
                and self.simulation_ready(next(iter(self.peers), None)),
                "active": bool(self.execution),
                "record": bool(self.last_run and self.last_run.tracking and self.last_run.tracking.finished),
                "run": self.execution.telemetry()
                if self.execution
                else self.last_run.state()
                if self.show_result
                else None,
            },
            "dual": self.dual,
            "partner": [*self.partner.goal()[0], *self.partner.goal()[1]] if self.dual else None,
            "missing": r.get("missing"),
            "nearby": {
                "available": self.can_search(),
                "state": self.near_state,
                "rows": self.near_rows,
                "undo": self.undo_target is not None
                and not self.link.owner
                and not self.vision.views
                and not self.editors,
            },
            "goal": [*cm, *task.pyr],
            "inspecting": active if comparing else None,
            "scores": r.get("scores", []),
            "peaks": np.rad2deg(np.max(np.abs(np.asarray(free) - task.start), axis=1)).tolist()
            if free and not self.dual
            else [],
            "fixtures": self.scenery.state(self.scene),
            "cameraEdit": dict(
                # Frame the calibrated work surface, never query task objects.
                workArea=[*self.scene.table_center[:2], *self.scene.table_size[:2], self.scene.table_yaw],
                height=self.scene.height, point=t.grasp.tolist(), tcp=t.tcp.tolist(), rotation=t.tool.as_matrix().tolist(),
                anchor=self.edits[self.side].anchor, undo=bool(self.edits[self.side].past),
                redo=bool(self.edits[self.side].future),
                routes=self.view.camera_routes if self.route and self.index == 0 else [],
            ),
            "vision": self.vision.state(self.scene.height),
            "isaac": self.isaac.state(self) if self.isaac else None,
            "revision": self.revision,
            "program": self.program.state(),
            "link": self.link.state(None),
            "robotPath": motion if not self.sources else None,
            "diagnostics": None if self.offline else self.diagnostics.state(self),
            "restore": self.previous is not None,
            "pinned": self.pinned is not None,
            "armGoal": self.goal_controls() if not self.teach else None,
            "planner": self.planner,
            "linearReady": self.linear_ready and self.status in ("planning", "no_ik", "movep_iterations"),
            "poseError": r.get("poseError"),
            "hasMoveP": self.movep is not None and not self.dual and self.limits == CURRENT,
            "scheduled": self.auto_due is not None,
            "scan": scan,
            "auto": self.auto,
            "speed": self.speed,
            "loop": self.loop,
            "chart": None if self.execution else self.chart,
            "page": self.page,
            "mode": self.mode,
            "side": self.side,
            "source": "frozen" if self.source == "feedback" and not self.link.owner else self.source,
            "snapshot": self.record.observed_at if self.record else None,
            "layers": self.view.layers,
            "pose": t.coordinates(),
            "offset": t.offset,
            "frame": t.frame,
            "pivot": t.pivot,
            "profile": self.limits.name,
            "limits": bounds(self.limits),
            "custom": bounds(self.custom),
            "q": np.rad2deg(q).tolist(),
            "ranges": np.rad2deg(self.limits.dynamic(q)).tolist(),
            "selected": self.selected,
            "openings": self.scene.openings,
            "status": self.status,
            "contact": self.contact,
            "stationaryContacts": task.stationary_contacts,
            "notice": self.notice,
            "ikSource": r.get("source"),
            "count": len(free),
            "total": len(r.get("solutions", [])),
            "index": self.index,
            "arm": None
            if show is None
            else np.rad2deg(show[SLICES[self.side]] if self.dual else show).tolist(),
            "mountExit": bool(self.route and r["paths"][0].get("mountExit")),
            "escape": bool(self.route and r["paths"][0].get("escape")),
            "kind": r["paths"][0]["kind"] if self.route else None,
            "duration": duration,
            "time": self.t,
            "playing": self.playing,
        }

    def run(self):
        last = monotonic()
        while not self.stop.is_set():
            try:
                timeout = (
                    0.033
                    if self.playing or self.program.playing or self.auto_due or self.survey.deadline
                    else 0.2
                )
                events = [self.queue.get(timeout=timeout)]
                while len(events) < 64 and not self.queue.empty():
                    events.append(self.queue.get_nowait())
            except Empty:
                events = []
            try:
                now = monotonic()
                refresh = False
                if self.sources:
                    events, refresh = self.sources.consume(self, events, now)
                    if self.sources.fit_status == "sampling" and now > self.sources.deadline:
                        self.sources.fit_status = "failed"
                        refresh = True
                elif self.isaac:
                    events, refresh = self.isaac.consume(self, events, now)
                was_playing = self.playing or self.program.playing
                p = self.program
                if p.playing:
                    p.time += (now - last) * self.speed
                    if p.time >= p.length:
                        p.time = p.time % p.length if self.loop else p.length
                        p.playing = self.loop
                if self.playing:
                    duration = self.route.duration
                    self.t += (now - last) * self.speed
                    if self.t >= duration:
                        self.t = self.t % duration if self.loop else float(duration)
                        self.playing = self.loop
                last = now
                self.notice = ""
                for event in events:
                    try:
                        self.apply(*event)
                    except OverflowError:
                        self.notice = "size"
                    except (IndexError, KeyError, TypeError, ValueError, AssertionError):
                        self.notice = "invalid"
                changed = self.survey.tick(self.dragging)
                changed = self.preview_linear(now) or changed
                changed = self.tick_auto_plan(now) or changed
                if not (
                    refresh or changed or events or was_playing or (self.link.owner and not self.offline)
                ):
                    if self.isaac or self.sources:
                        self.publish(None)
                    continue
                self.publish(json.dumps(self.state(), allow_nan=False))
            except Exception:
                self.playing = self.program.playing = False
                if self.execution:
                    self.execution.cancel.set()
                logger.exception("Tron2 GUI event failed")

    def publish(self, data):
        direction = self.target.tool.as_matrix()[:2, 0]
        norm = np.linalg.norm(direction)
        if norm > .001:
            direction = direction / norm
        else:
            yaw = np.deg2rad(self.target.pyr[1])
            direction = (np.cos(yaw), np.sin(yaw))
        pose = (*self.target.grasp, *direction, self.side, self.target.offset, bool(self.overhead_clients))
        if self.vision.section_pose != pose:
            self.vision.section_pose = pose
            if self.vision.status == "paused" and self.vision.volume is not None:
                self.vision.draw()
        for uid, socket in self.peers.items():
            try:
                packet = self.vision.packet
                section = self.vision.section_packet
                if packet and section and self.section_sent.get(uid) is not section:
                    socket.send(section)
                    self.section_sent[uid] = section
                if packet and data:
                    # Do not resend mesh or scan geometry at video rate.
                    outlines = self.view.goal[self.side].outlines
                    cloud = self.survey.view.camera_points
                    prior = self.sent_overlay.get(uid, (None, None))
                    updates = {}
                    if prior[0] is not outlines:
                        updates['parts'] = outlines
                    if prior[1] is not cloud:
                        updates['points'] = camera_edit.pack(cloud, '<f4')
                    if updates:
                        socket.send(json.dumps(dict(overlay=updates)))
                        self.sent_overlay[uid] = (outlines, cloud)
                if packet and self.delivered.get(uid) != packet["serial"]:
                    if self.isaac:
                        packet = dict(
                            packet,
                            telemetry=self.vision.state(self.scene.height),
                            rates=self.isaac.stats,
                            feedback=self.isaac.feedback(),
                            clawTargets=self.isaac.claw_targets,
                        )
                    elif self.sources:
                        packet = dict(
                            packet,
                            telemetry=self.vision.state(self.scene.height),
                            rates={"fps": self.vision.fps},
                            feedback=self.sources.feedback(self),
                        )
                    socket.send(json.dumps(packet))
                    self.delivered[uid] = packet["serial"]
                if data:
                    socket.send(data)
            except ConnectionClosed:
                pass
