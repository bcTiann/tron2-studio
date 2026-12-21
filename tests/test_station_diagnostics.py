"""Read-only observability. No robot connection is needed."""

import json
from concurrent.futures import Future
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task
from tron2_pose_studio.station.diagnostics import Diagnostics, review, summarize
from tron2_pose_studio.station.link import CLAW, JOINT, Frame, Link, Monitor, frame


class DiagnosticTests(TestCase):
    def setUp(self):
        self.scene = Scene("", "", ())
        self.pose = Pose(self.scene.start, self.scene.openings)
        self.now = monotonic()
        self.f = Frame(
            self.pose,
            (12.0, 12.004),
            self.now,
            (2, 8, 7),
            True,
            True,
            self.now + 0.003,
            self.now + 0.008,
            True,
            True,
        )
        self.s = SimpleNamespace(
            link=SimpleNamespace(
                owner="a", latest=self.f, stable=True, demo=False, args=SimpleNamespace(bundle=True)
            ),
            scene=self.scene,
            revision=3,
            route=None,
            source="feedback",
            percent=50,
            side="left",
            teach=False,
            program=SimpleNamespace(preview=False),
            editors=set(),
            inspector=None,
            vision=SimpleNamespace(inspect=False),
            dual=False,
            status="ok",
        )
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Diagnostics(self.temp.name)

    @skipUnless(find_spec("ompl"), "Needs reach extra")
    def test_sync_and_review_use_the_same_boundary_without_reloading(self):
        from tron2_pose_studio.station.app import Station

        q = list(self.pose.q)
        q[3] = CURRENT.lower[3] - np.deg2rad(1)
        pose = Pose(tuple(q), self.pose.claws)
        self.s.link.latest = replace(self.f, pose=pose)
        self.s.link.busy = False
        self.s.limits = CURRENT
        self.s.load = Mock()
        Station.sync(self.s)
        start, openings, source = self.s.load.call_args.args
        self.assertEqual(start[3], CURRENT.lower[3])
        self.assertEqual(source, "feedback")
        self.s.scene = replace(self.scene, start=start, openings=openings)
        Station.sync(self.s)
        self.s.load.assert_called_once()
        check = self.d.preflight(self.s)
        self.assertTrue(check["aligned"] and check["start_usable"])
        self.assertFalse(check["within_limits"])
        self.assertEqual(check["start_delta_deg"], 1)
        self.assertEqual(check["status"], "checking")
        task = Task(self.s.scene, limits=CURRENT)
        with patch("tron2_pose_studio.station.diagnostics.World") as factory:
            world = factory.return_value
            world.check_entry.return_value = False
            self.assertEqual(review(task, (), None, pose), "collision")
            world.check_entry.return_value = True
            self.assertEqual(review(task, (), None, pose), "no_path")
        self.assertEqual(self.s.link.latest.pose, pose)

    def test_frame_only_two_reads(self):
        monitor = Monitor("example.invalid", 5000, "demo")
        monitor.controller_version = (2, 8, 7)

        def answer(k, body):
            self.assertEqual(body, {})
            d = {"result": "success", "timestamp": 123456}
            if k == JOINT:
                d["q"] = list(self.pose.q)
            else:
                d.update(timestamp=123458, left_opening=50.0, right_opening=50.0)
            return {"accid": "demo", "data": d}

        with (
            patch.object(monitor, "request", side_effect=answer) as request,
            patch("tron2_pose_studio.station.link.monotonic", side_effect=[1, 1.002, 1.01]),
        ):
            f = frame(monitor)
        self.assertEqual([x.args[0] for x in request.call_args_list], [JOINT, CLAW])
        self.assertEqual(f.stamps, (123.456, 123.458))
        self.assertAlmostEqual(f.received - f.joint_received, 0.008)
        self.assertFalse(f.velocity_reported or f.axes_named)
        monitor._ws = Mock()
        for title, body in ((JOINT, {"q": [1]}), (CLAW, {"left_opening": 10}), ("request_movej", {})):
            with self.assertRaises(RuntimeError):
                monitor._send_request(title, body, "id")
        monitor._ws.send.assert_not_called()

    def test_stats_distinguish_received_from_advanced(self):
        def row(t, s):
            return replace(
                self.f, when=t, joint_received=t + 0.003, received=t + 0.008, stamps=(s, s + 0.004)
            ), True

        stats = summarize([row(0, 0), row(0.1, 0), row(0.2, 0.2), row(0.3, 0.3)])
        self.assertEqual(stats["poll_hz"], 10.0)
        self.assertAlmostEqual(stats["new_pair_hz"], 6.667)
        self.assertEqual(stats["duplicates"], [1, 1])
        self.assertEqual(stats["joint_rtt_ms"]["p95"], 3.0)
        self.assertEqual(stats["gripper_rtt_ms"]["p95"], 5.0)
        self.assertEqual(stats["pair_rtt_ms"]["p95"], 8.0)
        self.assertEqual(stats["pair_skew_ms"]["max"], 4.0)
        self.assertIsNone(summarize([row(0, 0)])["poll_hz"])
        self.assertNotIn("pair_skew_ms", summarize([(replace(self.f, version=(2, 4, 7)), True)]))

    def test_disconnect_marks_partial_and_report_excludes_device_and_pose(self):
        self.d.start()
        f = replace(
            self.f, when=self.d.since, joint_received=self.d.since + 0.003, received=self.d.since + 0.008
        )
        self.d.observe(f, True)
        self.d.complete(self.s, "interrupted")
        report = json.loads(self.d.export())
        self.assertEqual(report["result"], "interrupted")
        self.assertEqual(report["stats"]["pairs"], 1)
        self.assertNotIn("accid", report)
        self.assertNotIn("q", report)
        self.assertFalse(report["preflight"]["motion_enabled"])
        self.assertEqual(len(list(Path(self.temp.name).glob("*.json"))), 1)
        self.d.reset()
        self.assertIsNone(self.d.report)
        self.assertFalse(self.d.history)

    def test_snapshot_cannot_override_newer_feedback_or_plan(self):
        self.d.context = (3, None, self.pose)
        self.d.check = "no_path"
        self.assertEqual(self.d.preflight(self.s)["status"], "no_path")
        for changes, expected in [
            ({"identified": False}, "version"),
            ({"version": (2, 7, 1)}, "version"),
            ({"when": self.now - 1}, "stale"),
            ({"pose": Pose(self.pose.q, (0.0, 0.0))}, "mismatch"),
            ({"pose": Pose((7.0, *self.pose.q[1:]), self.pose.claws)}, "limits"),
        ]:
            self.s.link.latest = replace(self.f, **changes)
            self.assertEqual(self.d.preflight(self.s)["status"], expected)
        self.s.link.latest = self.f
        self.s.revision += 1
        self.assertEqual(self.d.preflight(self.s)["status"], "checking")
        future = Future()
        future.set_result("checked")
        self.d.invalidate()
        self.d.finish(future)
        self.assertIsNone(self.d.check)

    def test_no_velocity_or_missing_id_does_not_forge_identity(self):
        self.assertFalse(replace(self.f, identified=False).still(replace(self.f, stamps=(1, 2))))
        self.s.link.stable = False
        self.assertEqual(self.d.preflight(self.s)["status"], "moving")
        self.s.link.owner = None
        self.assertEqual(self.d.preflight(self.s)["status"], "disconnected")

    def test_stuck_claw_disconnects_with_advancing_joints(self):
        args = SimpleNamespace(
            offline=False, enable_motion=False, robot_host="example.invalid", robot_port=5000, robot_id="demo"
        )
        posted = []
        link = Link(args, lambda k, v: posted.append(k), lambda _: True)
        stop = Mock()
        stop.is_set.return_value = False
        stop.wait.return_value = False
        second = replace(self.f, received=self.f.received + 1.5, stamps=(13.5, self.f.stamps[1]))
        with (
            patch("tron2_pose_studio.station.link.Monitor") as monitor,
            patch("tron2_pose_studio.station.link.frame", side_effect=[self.f, second]),
        ):
            link.run(0, stop, self.scene)
        self.assertEqual(posted, ["feedback", "fault"])
        monitor.return_value.move_j.assert_not_called()
        monitor.return_value.close.assert_called_once()

    @skipUnless(find_spec("ruckig"), "Needs reach extra")
    def test_review_checks_measured_gap_and_final_samples(self):
        from tron2_pose_studio.station.timing import parameterize

        t = Task(self.scene, limits=CURRENT)
        q = t.start.copy()
        q[0] += 0.1
        route, _ = parameterize([t.start, q])
        actual = Pose((self.pose.q[0] + 0.001, *self.pose.q[1:]), self.pose.claws)
        with patch("tron2_pose_studio.station.diagnostics.World") as factory:
            world = factory.return_value
            world.valid.return_value = world.endpoint.return_value = world.check.return_value = True
            self.assertEqual(review(t, (40, 10, 3.5), route, actual), "checked")
            path = world.check.call_args.args[0]
            np.testing.assert_equal(path[0], actual.q[:7])
            np.testing.assert_equal(path[1], t.start)
            np.testing.assert_allclose(path[-1], q)
            self.assertGreater(len(path), 10)
            world.check.return_value = False
            self.assertEqual(review(t, (40, 10, 3.5), route, actual), "collision")
            self.assertEqual(review(t, (40, 10, 3.5), route, Pose(actual.q, (5, 5))), "mismatch")
