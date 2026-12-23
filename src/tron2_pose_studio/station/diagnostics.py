"""Read-only Tron2 GUI measurements. All timing is taken inside the existing poll loop."""

import json
import logging
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np

from ..presets import Pose
from ..reach.limits import CURRENT, planning_start
from ..reach.world import SLICES, World
from .link import AGE, CLAW, JOINT, near
from .timing import CHECK_STEP

logger = logging.getLogger(__name__)
WINDOW = 30.0


def distribution(values):
    if not len(values):
        return None
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.round(np.percentile(values, [50, 95, 99, 100]), 3).tolist(),
            strict=True,
        )
    )


def summarize(rows):
    if not rows:
        return {}
    frames = [r[0] for r in rows]
    times = np.asarray([[f.when, f.joint_received, f.received] for f in frames])
    stamps = np.asarray([f.stamps for f in frames])
    elapsed = times[-1, 2] - times[0, 2]
    steps = np.diff(stamps, axis=0)
    fresh = (steps > 0).all(axis=1)
    ms = np.diff(times, axis=1) * 1000
    result = {
        "pairs": len(rows),
        "span_s": round(float(elapsed), 3),
        "poll_hz": round((len(rows) - 1) / float(elapsed), 3) if elapsed > 0 else None,
        "new_pair_hz": round(int(fresh.sum()) / float(elapsed), 3) if elapsed > 0 else None,
        "joint_rtt_ms": distribution(ms[:, 0]),
        "gripper_rtt_ms": distribution(ms[:, 1]),
        "pair_rtt_ms": distribution(ms.sum(axis=1)),
        "interval_ms": distribution(np.diff(times[:, 2]) * 1000),
        "pair_over_10ms": int(np.count_nonzero(ms.sum(axis=1) > 10)),
        "pair_over_age": int(np.count_nonzero(ms.sum(axis=1) > AGE * 1000)),
        "stable_pairs": sum(bool(stable) for _, stable in rows),
        "verified_pairs": sum(f.verified for f in frames),
        "named_pairs": sum(f.axes_named for f in frames),
        "dq_pairs": sum(f.velocity_reported for f in frames),
        "joint_range_deg": round(float(np.max(np.rad2deg(np.ptp([f.pose.q for f in frames], axis=0)))), 6),
        "duplicates": [int(v) for v in np.sum(steps == 0, axis=0)],
        "rollback": [int(v) for v in np.sum(steps < 0, axis=0)],
    }
    if all(f.verified for f in frames):
        result["pair_skew_ms"] = distribution(abs(stamps[:, 0] - stamps[:, 1]) * 1000)
        result["joint_step_ms"] = distribution(steps[:, 0] * 1000)
        result["gripper_step_ms"] = distribution(steps[:, 1] * 1000)
    return result


def review(task, cm, route, pose, pair=None):
    """Verify feedback alignment. Repeat geometry checks only for Tron2 GUI routes."""
    try:
        start = Pose(planning_start(pose.q, CURRENT), pose.claws)
    except ValueError:
        return "mismatch"
    if task.limits != CURRENT or not near(start, Pose(task.scene.start, task.scene.openings)):
        return "mismatch"
    if not pair and getattr(route, "mode", None) in ("MoveP", "MoveL"):
        # Native pose commands use the controller's own geometric acceptance.
        if not 0 < route.duration <= 600 or route.vertices.shape[1] != 7:
            return "unsupported"
        expected = task.scene.start[SLICES[task.side]]
        return "checked" if np.allclose(route.vertices[0], expected, rtol=0, atol=1e-8) else "mismatch"
    actual = replace(task, scene=replace(task.scene, start=pose.q, openings=pose.claws))
    if pair:
        from .dual import PairWorld

        w = PairWorld(actual)
        axes = slice(14)
    else:
        w = World(actual)
        axes = SLICES[task.side]
    if getattr(route, "mount_pairs", ()):
        vertices = route.vertices
        if (route.mode != "direct" or vertices.shape != (2, len(w.ids))
                or not 0 < route.duration <= 600
                or not np.allclose(vertices[0], task.scene.start[axes], rtol=0, atol=1e-8)):
            return "unsupported"
        if pair:
            for arm, target in pair:
                if not World(replace(arm, scene=actual.scene)).endpoint(
                    vertices[-1, SLICES[arm.side]], arm.target(target)
                ):
                    return "endpoint"
        elif not w.endpoint(vertices[-1], actual.target(cm)):
            return "endpoint"
        pairs = w.mount_exit_pairs(vertices[-1], expected=route.mount_pairs)
        return "checked" if pairs is not None else "collision"
    projected = np.asarray(start.q[axes])
    if not w.valid(projected):
        # A direct MoveJ starts at measured feedback, not the slightly
        # different planned start. Check that actual line again at dispatch.
        if (pair or route is None or route.vertices.shape not in ((2, 7), (3, 7))
                or (len(route.vertices) == 3 and route.mode != "stops")
                or not 0 < route.duration <= 600
                or not np.allclose(route.vertices[0], task.scene.start[axes], rtol=0, atol=1e-8)
                or not w.endpoint(route.vertices[-1], actual.target(cm))
                or not w.exit_route([pose.q[axes], *route.vertices[1:]])):
            return "collision"
        return "checked"
    if not np.array_equal(pose.q[axes], projected) and not w.check_entry(pose.q[axes], projected, CHECK_STEP):
        return "collision"
    if route is None:
        return "no_path"
    if not 0 < route.duration <= 600 or route.vertices.shape[1] != len(projected):
        return "unsupported"
    if not np.allclose(route.vertices[0], task.scene.start[axes], rtol=0, atol=1e-8):
        return "mismatch"
    # Include the measured-to-planned gap, waypoints, and the exact timed trajectory.
    times = np.union1d(route.times, np.arange(0, route.duration, 0.01))
    path = route.sample(times)[0]
    if pair:
        for t, goal in pair:
            if not World(replace(t, scene=actual.scene)).endpoint(path[-1, SLICES[t.side]], t.target(goal)):
                return "endpoint"
    elif not w.endpoint(path[-1], actual.target(cm)):
        return "endpoint"
    if not w.check(np.vstack([projected, path]), CHECK_STEP):
        return "collision"
    return "checked"


class Diagnostics:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.history = deque(maxlen=120)
        self.live = {}
        self.rows = None
        self.report = None
        self.saved = False
        self.progress = 0.0
        self.last_summary = 0.0
        self.started = None
        self.check = None
        self.pending = None
        self.context = None

    def invalidate(self):
        if self.pending:
            self.pending.cancel()
        self.check = self.pending = self.context = None

    def reset(self):
        self.invalidate()
        self.history.clear()
        self.live = {}
        self.last_summary = 0.0
        self.rows = None
        self.progress = 0.0
        self.saved = False
        self.report = None

    def start(self):
        if self.rows is not None:
            raise ValueError("Observation already in progress")
        self.rows = []
        self.report = None
        self.saved = False
        self.progress = 0.0
        self.started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.since = monotonic()

    def observe(self, f, stable):
        self.history.append((f, stable))
        if len(self.history) <= 2 or f.received - self.last_summary >= 0.5:
            self.live = summarize(self.history)
            self.last_summary = f.received
        if self.rows is not None and f.when >= self.since:
            self.rows.append((f, stable))
            self.progress = min(1.0, (f.received - self.rows[0][0].received) / WINDOW)

    def request(self, station):
        link = station.link
        f = link.latest
        if link.demo or not link.owner or not f or not f.verified or not f.fresh() or not link.stable:
            return
        if (
            station.teach
            or station.source != "feedback"
            or (station.dual and not getattr(station, "sources", None))
            or station.status in ("solving", "planning")
        ):
            return
        if self.context is not None:
            rev, route, pose = self.context
            if rev == station.revision and station.route is route and near(pose, f.pose):
                return
        self.invalidate()
        self.context = (station.revision, station.route, f.pose)
        pair = None
        if station.dual:
            from .dual import pair_tasks

            pair = pair_tasks(*station.task(), station.partner)
        self.pending = station.pool.submit(review, *station.task(), station.route, f.pose, pair)
        self.pending.add_done_callback(lambda fut: station.post("reviewed", fut))

    def finish(self, fut):
        if self.pending is not fut:
            return
        self.pending = None
        try:
            self.check = fut.result()
        except Exception:
            self.check = "failed"
            logger.exception("Read-only model review failed")

    def preflight(self, station):
        link = station.link
        f = link.latest
        data = {
            "mode": "servo_j" if getattr(link.args, "enable_motion", False) else "read_only",
            "motion_enabled": bool(getattr(link.args, "enable_motion", False)),
            "control_mode_verified": False,
            "environment_verified": False,
            "hardware_dynamics_verified": False,
            "calibration_loaded": bool(link.args.bundle),
            "revision": station.revision,
        }
        if not link.owner or not f or link.demo:
            return dict(data, status="disconnected")
        diff = np.rad2deg(abs(np.subtract(f.pose.q, station.scene.start)))
        try:
            planned = Pose(planning_start(f.pose.q, CURRENT), f.pose.claws)
        except ValueError:
            planned = None
        data.update(
            version=".".join(map(str, f.version or ())),
            identified=f.identified,
            verified=f.verified,
            fresh=bool(f.fresh()),
            stable=bool(f.fresh() and link.stable),
            within_limits=CURRENT.accepts(f.pose.q),
            start_usable=planned is not None,
            start_delta_deg=round(float(np.max(diff)), 5),
            grippers_match=f.pose.claws == station.scene.openings,
            aligned=bool(
                station.source == "feedback"
                and planned is not None
                and near(planned, Pose(station.scene.start, station.scene.openings))
            ),
            path=station.result["paths"][0]["kind"] if station.route else None,
            speed_percent=station.percent,
            side=station.side,
        )
        if not f.verified:
            status = "version"
        elif not f.fresh():
            status = "stale"
        elif not data["start_usable"]:
            status = "limits"
        elif not link.stable:
            status = "moving"
        elif (
            station.teach
            or station.program.preview
            or station.editors
            or station.inspector
            or station.vision.inspect
        ):
            status = "workspace"
        elif not data["aligned"]:
            status = "mismatch"
        elif (
            self.context is None
            or self.context[0] != station.revision
            or self.context[1] is not station.route
            or not near(self.context[2], f.pose)
        ):
            status = "checking"
        elif not data["calibration_loaded"]:
            status = "calibration"
        else:
            status = self.check or "checking"
        return dict(data, status=status)

    def complete(self, station, outcome):
        rows, self.rows = self.rows, None
        if rows is None:
            return
        self.report = {
            "schema": "tron2.read-only.v1",
            "started": self.started,
            "result": outcome,
            "requested_s": WINDOW,
            "poll_rest_ms": 100,
            "read_requests": [JOINT, CLAW],
            "stats": summarize(rows),
            "preflight": self.preflight(station),
            "timing_columns": ["start_ms", "joint_rtt_ms", "gripper_rtt_ms", "stable", "verified"],
            "timing": [
                [
                    round((f.when - rows[0][0].when) * 1000, 3),
                    round((f.joint_received - f.when) * 1000, 3),
                    round((f.received - f.joint_received) * 1000, 3),
                    bool(stable),
                    f.verified,
                ]
                for f, stable in rows
            ],
        }
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("read-only-%Y%m%d-%H%M%S-%f.json")
            with (self.folder / name).open("xb") as out:
                out.write(self.export())
            self.saved = True
        except OSError:
            logger.exception("Could not save observation to local cache")

    def export(self):
        if not self.report:
            raise ValueError("No report")
        return json.dumps(self.report, allow_nan=False, indent=2).encode()

    def state(self, station):
        return {
            "live": self.live,
            "preflight": self.preflight(station),
            "recording": self.rows is not None,
            "progress": round(self.progress, 3),
            "result": self.report["result"] if self.report else None,
            "stats": self.report["stats"] if self.report else None,
            "saved": self.saved,
        }
