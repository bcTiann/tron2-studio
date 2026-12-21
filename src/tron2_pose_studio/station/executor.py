"""Offline trajectory tracking. No hardware transport, SDK calls or motion modes."""

import json
import logging
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np

from ..client import PROTOCOL_JOINT_NAMES
from ..reach.world import SLICES, World
from .dual import PairWorld
from .timing import CHECK_STEP

logger = logging.getLogger(__name__)
DT = 0.01
WARN_DEG = 2.0
STOP_DEG = 4.0
MISSING_TICKS = 12
SETTLE_TICKS = 3


@dataclass(frozen=True)
class Reading:
    tick: int
    time: float
    target: tuple
    measured: tuple | None
    error: float | None
    peak: float
    status: str
    warning: bool
    stable: bool = False


class SimulatedController:
    """First-order discrete joint response. A simulated stop holds immediately."""

    def __init__(self, start):
        self.position = np.array(start, dtype=float)
        self.fault = None

    def propose(self, command):
        if self.fault == "drop":
            return None
        if self.fault == "stall":
            return self.position.copy()
        return self.position + 0.4 * (command - self.position)

    def hold(self):
        # End fault injection and allow independent stationary readback.
        self.fault = None


class Tracking:
    """One immutable plan per simulation. step() advances exactly one simulated tick."""

    def __init__(self, route, start, check, endpoint=None):
        self.endpoint = endpoint
        self.route = route
        self.controller = SimulatedController(start)
        self.check = check
        self.tick = self.missing = self.quiet = self.warning_ticks = 0
        self.peak = 0.0
        self.unchanged = 0
        self.reason = None
        self.frames = []
        self.target = np.asarray(start, dtype=float)
        self.time = 0.0
        self.stable = False
        if route.duration > 600 or not 0 < route.duration:
            raise ValueError("Invalid simulation duration")
        if not np.allclose(route.sample(0)[0], start, atol=1e-8, rtol=0):
            raise ValueError("Start has changed")
        if check is not None and not check([self.target, self.target], CHECK_STEP):
            raise ValueError("Invalid simulation start")
        self.record(self.target, 0.0)

    @property
    def finished(self):
        return self.stable or self.reason == "invalid"

    def record(self, measured, error):
        if error is not None:
            self.peak = max(self.peak, error)
        self.frames.append(
            Reading(
                self.tick,
                self.time,
                tuple(self.target),
                None if measured is None else tuple(measured),
                error,
                self.peak,
                self.reason or "running",
                bool(self.missing or self.warning_ticks),
                self.stable,
            )
        )
        return self.frames[-1]

    def stop(self, reason):
        if self.reason is None:
            self.reason = reason
            self.quiet = 0
            self.controller.hold()

    def step(self):
        if self.finished:
            raise RuntimeError("A stopped run cannot resume")
        self.tick += 1
        if self.reason:
            # No more setpoints. Require three identical, valid reads before rebasing.
            q = self.controller.position
            if self.check is not None and not self.check([q, q], CHECK_STEP):
                self.reason = "invalid"
                return self.record(None, None)
            self.quiet = self.quiet + 1 if np.array_equal(self.last_position, q) else 1
            self.stable = self.quiet >= SETTLE_TICKS
            return self.record(q, self.error(q))

        self.time = min(self.tick * DT, self.route.duration)
        self.target = self.route.sample(self.time)[0]
        next_q = self.controller.propose(self.target)
        if next_q is None:
            self.missing += 1
            if self.missing >= MISSING_TICKS:
                self.stop("timeout")
            return self.record(None, None)
        self.missing = 0
        previous = self.controller.position
        if not np.isfinite(next_q).all() or (self.check is not None and not self.check([previous, next_q], CHECK_STEP)):
            self.stop("blocked")
            return self.record(previous, self.error(previous))

        self.controller.position = next_q
        error = self.error(next_q)
        self.warning_ticks = self.warning_ticks + 1 if error > WARN_DEG else 0
        # Detect frozen feedback from readings, independently of the injection switch.
        self.unchanged = self.unchanged + 1 if np.array_equal(next_q, previous) and error > 0.001 else 0
        at_end = self.time >= self.route.duration
        still = np.max(abs(next_q - previous)) <= np.deg2rad(0.0001)
        self.quiet = self.quiet + 1 if at_end and error <= 0.001 and still else 0
        if error >= STOP_DEG or self.warning_ticks >= 20 or self.unchanged >= 25:
            self.stop("tracking")
        elif self.quiet >= SETTLE_TICKS:
            self.reason = "arrived" if self.endpoint is None or self.endpoint(next_q) else "endpoint"
            self.stable = True
        elif self.tick * DT > self.route.duration + 1:
            self.stop("tracking")
        return self.record(next_q, error)

    @property
    def last_position(self):
        return self.frames[-1].measured

    def error(self, q):
        return float(np.rad2deg(np.max(np.abs(self.target - q))))

    def inject(self, fault):
        if fault not in ("drop", "stall") or self.reason or self.controller.fault:
            raise ValueError("Fault unavailable")
        self.controller.fault = fault
        self.fault_tick = self.tick


class Run:
    """Dedicated worker. Messages to the UI are decimated independently of setpoints."""

    def __init__(self, owner, route, tasks, kind, post, present):
        self.owner, self.route, self.tasks, self.kind = owner, route, tasks, kind
        self.post, self.present = post, present
        self.cancel = Event()
        self.stall = Event()
        self.drop = Event()
        self.tracking = None
        self.thread = Thread(target=self.run, daemon=True, name="studio-offline-executor")
        self.scene = tasks[0][0].scene
        self.axes = slice(14) if len(tasks) == 2 else SLICES[tasks[0][0].side]
        self.status = "starting"
        self.frame = None
        self.trail = []
        self.wall = 0.0
        self.measured = tuple(self.scene.start)
        self.fault = None
        self.goal_errors = {}

    def full(self, values):
        joints = list(self.scene.start)
        joints[self.axes] = values
        return tuple(joints)

    def run(self):
        native = self.kind in ("MoveP", "MoveL")

        started = monotonic()
        try:
            task = self.tasks[0][0]
            world = PairWorld(task) if len(self.tasks) == 2 else World(task)
            tips = [World(t) for t, _ in self.tasks]

            def at_goal(measured):
                # Recompute the controlled point and tool orientation from simulated feedback.
                errors = {}
                for i, (tip, (task, cm)) in enumerate(zip(tips, self.tasks, strict=True)):
                    q = measured[7 * i : 7 * i + 7]
                    position, rotation = tip.fk(q)
                    target = task.target(cm)
                    cosine = np.clip((np.trace(rotation.T @ task.goal) - 1) * 0.5, -1, 1)
                    errors[task.side] = {
                        "position_mm": float(np.linalg.norm(position - target) * 1000),
                        "orientation_deg": float(np.rad2deg(np.arccos(cosine))),
                        "passed": bool(np.allclose(q, self.route.vertices[-1]) if native
                                       else tip.endpoint(q, target)),
                    }
                self.goal_errors = errors
                return all(e["passed"] for e in errors.values())

            tracking = self.tracking = Tracking(self.route, self.scene.start[self.axes], None if native else world.check, at_goal)
            wake = monotonic()
            while not tracking.finished:
                if not self.present():
                    tracking.stop("detached")
                elif self.cancel.is_set():
                    tracking.stop("stopped")
                elif (
                    not tracking.reason
                    and not tracking.controller.fault
                    and (self.drop.is_set() or self.stall.is_set())
                ):
                    tracking.inject("drop" if self.drop.is_set() else "stall")
                frame = tracking.step()
                if frame.tick % 4 == 0 or tracking.finished:
                    points = None
                    if frame.measured is not None:
                        points = [
                            w.fk(frame.measured[i * 7 : i * 7 + 7])[0].copy() for i, w in enumerate(tips)
                        ]
                    self.post("tracked", (self, frame, points, monotonic() - started))
                if not tracking.finished:
                    # Do not burst through missed deadlines after a scheduling stall.
                    wake = max(wake + DT, monotonic())
                    if tracking.reason:
                        sleep(DT)
                    else:
                        self.cancel.wait(max(0.0, wake - monotonic()))
        except Exception:
            logger.exception("Offline run rejected or interrupted")
            self.post("tracked", (self, None, None, monotonic() - started))

    def update(self, frame, points, wall):
        self.frame, self.wall = frame, wall
        if not frame:
            self.status = "invalid"
            return True
        if frame.measured is not None:
            self.measured = self.full(frame.measured)
        if points is not None:
            self.trail.append(points)
        if frame.stable or frame.status == "invalid":
            self.status = frame.status
            return True
        self.status = "running" if frame.status == "running" else "settling"
        return False

    def telemetry(self):
        data = self.state()
        f = self.frame
        data["reference"] = np.rad2deg(f.target if f else self.scene.start[self.axes]).round(3).tolist()
        data["measured"] = np.rad2deg(self.measured[self.axes]).round(3).tolist()
        return data

    def state(self):
        f = self.frame
        return {
            "status": self.status,
            "time": f.time if f else 0.0,
            "duration": self.route.duration,
            "percent": self.route.percent,
            "kind": self.kind,
            "fault": self.fault,
            "error": f.error if f else None,
            "peak": f.peak if f else 0.0,
            "warning": f.warning if f else False,
            "stable": bool(f and f.stable),
            "tick": f.tick if f else 0,
            "wall": self.wall,
            "goal_errors": self.goal_errors,
        }

    def export(self):
        if not self.tracking or not self.tracking.finished:
            raise ValueError("No completed simulation")
        rows = self.tracking.frames
        data = {
            "schema": "tron2.simulated-tracking.v1",
            "simulation_only": True,
            "summary": self.state(),
            "joint_names": list(PROTOCOL_JOINT_NAMES),
            "active": [t.side for t, _ in self.tasks],
            "gripper_opening_percent": list(self.scene.openings),
            "tick_s": DT,
            "final_state_rad": self.measured if self.frame and self.frame.stable else None,
            "plan_waypoint_times_s": self.route.times.tolist(),
            "plan_waypoints_rad": self.route.vertices.tolist(),
            "interpolation": self.route.mode,
            "fault_tick": getattr(self.tracking, "fault_tick", None),
            "samples": [
                {
                    "tick": f.tick,
                    "reference_s": f.time,
                    "reference_rad": self.full(f.target),
                    "feedback_rad": None if f.measured is None else self.full(f.measured),
                    "max_error_deg": f.error,
                    "status": f.status,
                    "stable": f.stable,
                    "warning": f.warning,
                }
                for f in rows
            ],
        }
        return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
