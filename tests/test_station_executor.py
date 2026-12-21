"""Offline simulation of tracking and its Studio state transitions."""

import json
from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task
from tron2_pose_studio.station.timing import parameterize

AVAILABLE = find_spec("ruckig") and find_spec("ompl")
if AVAILABLE:
    from tron2_pose_studio.station.app import Station
    from tron2_pose_studio.station.executor import DT, MISSING_TICKS, Run, Tracking


def clear(path, step):
    return True


@skipUnless(AVAILABLE, "Needs reach extra")
class SimulationTests(TestCase):
    def setUp(self):
        self.task = Task(Scene("", "", ()), limits=CURRENT)
        self.start = self.task.start
        self.end = self.start + np.array([0.6, 0.15, 0, 0, 0, 0, 0])
        self.route, _ = parameterize([self.start, self.end])
        self.run = Tracking(self.route, self.start, clear)

    def finish(self):
        for _ in range(1500):
            if self.run.finished:
                return self.run.frames[-1]
            self.run.step()
        self.fail("Executor did not stop")

    def test_reference_and_feedback_are_independent(self):
        final = self.finish()
        self.assertEqual(final.status, "arrived")
        self.assertTrue(final.stable)
        self.assertGreater(final.peak, 0.1)
        self.assertLess(final.error, 0.001)
        rows = self.run.frames
        np.testing.assert_allclose([x.target for x in rows], self.route.sample(np.arange(len(rows)) * DT)[0])
        self.assertGreater(final.tick * DT, self.route.duration)
        with self.assertRaises(RuntimeError):
            self.run.step()

    def test_settled_joints_alone_do_not_establish_endpoint_success(self):
        self.run = Tracking(self.route, self.start, clear, lambda q: False)
        final = self.finish()
        self.assertTrue(final.stable)
        self.assertEqual(final.status, "endpoint")

    def test_no_reuse_after_manual_stop(self):
        for _ in range(41):
            self.run.step()
        stopped = self.run.controller.position.copy()
        self.run.stop("stopped")
        final = self.finish()
        self.assertEqual(final.status, "stopped")
        np.testing.assert_equal(final.measured, stopped)
        self.assertFalse(np.array_equal(stopped, self.start))
        with self.assertRaises(ValueError):
            Tracking(self.route, stopped, clear)
        updated, _ = parameterize([stopped, self.end])
        self.run = Tracking(updated, stopped, clear)
        self.assertEqual(self.finish().status, "arrived")

    def test_no_feedback_timeout_and_reacquisition(self):
        for _ in range(20):
            self.run.step()
        stopped = self.run.controller.position.copy()
        self.run.inject("drop")
        for _ in range(MISSING_TICKS):
            frame = self.run.step()
            self.assertIsNone(frame.measured)
            self.assertIsNone(frame.error)
        self.assertFalse(frame.stable)
        self.assertEqual(frame.status, "timeout")
        final = self.finish()
        self.assertTrue(final.stable)
        self.assertEqual(final.time, frame.time)
        np.testing.assert_equal(final.measured, stopped)

    def test_tracking_error_warns_and_stops(self):
        for _ in range(37):
            self.run.step()
        self.run.inject("stall")
        final = self.finish()
        self.assertEqual(final.status, "tracking")
        self.assertLess(final.time, self.route.duration)
        self.assertTrue(any(f.warning and f.status == "running" for f in self.run.frames))

    def test_invalid_and_blocked_feedback(self):
        with self.assertRaises(ValueError):
            Tracking(self.route, self.start, lambda *_: False)
        self.run.check = lambda path, step: np.array_equal(path[0], path[1])
        final = self.finish()
        self.assertTrue(final.stable)
        self.assertEqual(final.status, "blocked")
        np.testing.assert_allclose(final.measured, self.start)
        self.run = Tracking(self.route, self.start, clear)
        self.run.stop("stopped")
        self.run.check = lambda *_: False
        final = self.finish()
        self.assertEqual(final.status, "invalid")
        self.assertFalse(final.stable)

    def test_detour_passes_through_interior_points(self):
        q = np.tile(self.start, (11, 1))
        u = np.linspace(0, 1, 11)
        q[:, 0] += u * 0.6
        q[:, 1] += 0.25 * np.sin(u * np.pi)
        trajectory, _ = parameterize(q, clear)
        self.run = Tracking(trajectory, self.start, clear)
        self.assertEqual(self.finish().status, "arrived")
        self.assertGreater(max(row.measured[1] for row in self.run.frames) - self.start[1], 0.24)

    def test_detached_worker_stops_without_ui(self):
        records = []
        run = Run(
            "a", self.route, [(self.task, None)], "C1", lambda _, info: records.append(info), lambda: False
        )
        with patch("tron2_pose_studio.station.executor.World") as world:
            world.return_value.check.return_value = True
            run.thread.start()
            run.thread.join(2)
        self.assertFalse(run.thread.is_alive())
        for _, frame, points, wall in records:
            run.update(frame, points, wall)
        self.assertEqual(run.status, "detached")
        self.assertTrue(run.frame.stable)
        np.testing.assert_equal(run.measured, self.task.scene.start)

    def test_export_contains_sixteen_axes(self):
        run = Run("a", self.route, [(self.task, None)], "C1", Mock(), lambda: True)
        run.tracking = self.run
        with self.assertRaises(ValueError):
            run.export()
        run.update(self.finish(), None, 1.0)
        data = json.loads(run.export())
        self.assertTrue(data["simulation_only"])
        self.assertEqual(len(data["samples"]), len(self.run.frames))
        for f in data["samples"]:
            np.testing.assert_equal(f["feedback_rad"][7:], self.task.scene.start[7:])
        np.testing.assert_allclose(data["final_state_rad"][:7], self.end, atol=2e-5)

    def station(self):
        s = Station.__new__(Station)
        s.offline = True
        s.execution = s.last_run = s.hold = s.inspector = None
        s.show_result = s.dragging = False
        s.playing = True
        s.editors = set()
        s.vision = SimpleNamespace(inspect=False)
        s.link = SimpleNamespace(owner=None)
        s.program = SimpleNamespace(preview=False)
        s.status = "ok"
        s.route = self.route
        s.percent = 100
        s.revision = 9
        s.page = "workspace"
        s.index = 0
        s.peers = {"a": Mock()}
        s.access = {"a": "token"}
        s.stop = Event()
        return s

    def test_confirmation_expiry_and_start_guards(self):
        s = self.station()
        self.assertTrue(s.simulation_ready("a"))
        with patch("tron2_pose_studio.station.app.monotonic", side_effect=[1.0, 1.8, 2.0, 9.0]):
            for _ in range(2):
                s.simulate("a", ["press", 9, 100])
                s.simulate("a", ["start", 9, 100])
                self.assertIsNone(s.execution)
                self.assertIsNone(s.hold)
        s.simulate("a", ["press", 9, 100])
        s.simulate("a", ["release", 9, 100])
        self.assertIsNone(s.hold)
        with self.assertRaises(ValueError):
            s.simulate("a", ["start", 8, 100])
        s.peers["b"] = Mock()
        self.assertFalse(s.simulation_ready("a"))
        s.peers.pop("b")
        s.link.owner = "a"
        self.assertFalse(s.simulation_ready("a"))
        s.link.owner = None
        s.offline = False
        with self.assertRaises(ValueError):
            s.simulate("a", ["press", 9, 100])

    def test_active_session_blocks_edits_and_does_not_restart(self):
        s = self.station()
        s.execution = Mock(owner="a")
        for key in ("play", "plan", "trajectory", "reset", "pose", "dual", "link", "program", "page"):
            s.apply(key, None, "a")
        self.assertIs(s.route, self.route)
        s.simulate("a", ["stop", 9, 100])
        s.execution.cancel.set.assert_called_once()
        s.execution.thread.start.assert_not_called()
