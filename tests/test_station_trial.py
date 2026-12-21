"""No sockets. Check single-use authority, route shape, observation and fault boundaries."""

import json
import time
from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task
from tron2_pose_studio.station import trial, trial_plan
from tron2_pose_studio.station.timing import parameterize


class TrialTests(TestCase):
    def setUp(self):
        self.client = trial.TrialClient("example.invalid", 5000, "fake")
        self.client._ws = Mock()
        self.info = {
            "working_mode": "developer_mode",
            "working_mode_valid": True,
            "motor": "OK",
            "imu": "OK",
            "compliant_enable": False,
            "compliant_enable_valid": True,
            "enable_vr_follow_head": False,
            "enable_vr_follow_head_valid": True,
            "sw_version": "2.8.7",
        }
        self.client.info = self.info
        self.client.controller_version = (2, 8, 7)

    def test_firmware_minimum_and_explicit_fault(self):
        self.client.controller_version = (2, 8, 6)
        with self.assertRaises(ValueError):
            self.client.ready(True)
        self.client.controller_version = (2, 8, 8)
        self.client.ready(True)
        for result in ["success", "accepted", "notice"]:
            self.client._on_notification({"title": "notify_servoJ", "data": {"result": result}})
            self.client.check()
        self.client._on_notification(
            {"title": "notify_robot_info", "accid": "fake", "data": dict(self.info, motor="ERROR")}
        )
        with self.assertRaisesRegex(ValueError, "Motor"):
            self.client.check()

    def test_complete_stream_has_no_motion_poll_or_hold(self):
        start = SimpleNamespace(pose=Pose((0.0,) * 16, (0.0, 0.0)))
        log = {}
        commands = np.linspace(np.zeros(16), np.full(16, 0.2), 12)
        with patch.object(self.client, "request") as request:
            trial.run_stream(self.client, commands, start, Event(), log, True)
            request.assert_not_called()
        msgs = [json.loads(call.args[0]) for call in self.client._ws.send.call_args_list]
        self.assertEqual([m["title"] for m in msgs], [trial.SERVO] * 12)
        np.testing.assert_array_equal([m["data"]["q"] for m in msgs], commands)

    def test_operator_cancel_only_stops_sending(self):
        stop = Event()
        self.client._ws.send.side_effect = lambda _: stop.set()
        start = SimpleNamespace(pose=Pose((0.0,) * 16, (0.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "Operator stop"):
            trial.run_stream(self.client, np.zeros((301, 16)), start, stop, {}, True)
        self.assertEqual(self.client._ws.send.call_count, 1)
        self.assertEqual(json.loads(self.client._ws.send.call_args.args[0])["title"], trial.SERVO)

    def test_confirmation_defaults_to_no(self):
        for answer, expected in [("", False), ("N", False), ("yes", True), ("y", True)]:
            with patch("builtins.input", return_value=answer):
                self.assertEqual(trial.confirm(), expected)

    def test_no_direct_writes_or_unhold(self):
        for client in [self.client, trial.Observer("example.invalid", 5000, "fake")]:
            for title, data in [
                (trial.SERVO, {}),
                (trial.ACTION, {"action": "hold"}),
                (trial.ACTION, {"action": "home"}),
                (trial.ACTION, {"action": "calibration"}),
                (trial.ACTION, {"action": "unhold"}),
                ("request_movej", {}),
                ("request_set_limx_2fclaw_cmd", {}),
            ]:
                with self.assertRaises(RuntimeError):
                    client._send_request(title, data, "fake")
        self.client._ws.send.assert_not_called()

    def test_home_never_retries_even_on_rejection(self):
        reply = {"accid": "fake", "data": {"action": "home", "result": "fail", "message": "busy"}}
        with patch.object(self.client, "request", return_value=reply) as request:
            with self.assertRaisesRegex(ValueError, "busy"):
                self.client.home_once()
            with self.assertRaises(ValueError):
                self.client.home_once()
            request.assert_called_once_with(trial.ACTION, {"action": "home"})

    def test_one_frame_no_ack_and_async_rejection(self):
        c = self.client
        row = [0.0] * 16
        c.sequence = [row, row]
        with self.assertRaises(ValueError):
            c.send_next(row.copy())
        c.send_next(row)
        msg = json.loads(c._ws.send.call_args.args[0])
        self.assertEqual(msg["data"], {"q": row, "filter_ratio": 1.0})
        c._on_notification({"title": "notify_servoJ", "data": {"result": "fail_motor"}})
        with self.assertRaisesRegex(ValueError, "fail_motor"):
            c.send_next(row)
        self.assertEqual(c.index, 1)
        self.assertFalse(c._pending_requests)

    def test_preflight_cancel_never_holds(self):
        stop = Event()
        stop.set()
        start = SimpleNamespace(pose=Pose((0.0,) * 16, (0.0, 0.0)), when=time.monotonic(), stamps=(0.0, 0.0))
        log = {}
        with self.assertRaisesRegex(ValueError, "Operator stop"):
            trial.run_stream(self.client, np.zeros((601, 16)), start, stop, log, True)
        self.assertEqual(log["motion_attempts"], 0)
        self.client._ws.send.assert_not_called()

    def test_sdk_rejection_only_stops_sending(self):
        c = self.client
        start = SimpleNamespace(pose=Pose((0.0,) * 16, (0.0, 0.0)))
        c._ws.send.side_effect = lambda _: c._on_notification(
            {"title": "notify_servoJ", "data": {"result": "fail_motor"}}
        )
        with self.assertRaisesRegex(ValueError, "fail_motor"):
            trial.run_stream(c, np.zeros((20, 16)), start, Event(), {}, True)
        self.assertEqual(c._ws.send.call_count, 1)

    @skipUnless(find_spec("ruckig"), "reach extra")
    def test_prefix_tracks_direct_and_spline(self):
        for size in (2, 17):
            u = np.linspace(0, 1, size)
            path = np.column_stack([u, u**2, np.sin(2 * u), np.zeros((size, 4))])
            r, _ = parameterize(path, lambda *_: True)
            q = trial_plan.prefix(r, 5)
            self.assertEqual(q.shape[1], 7)
            np.testing.assert_allclose(q[0], path[0], atol=1e-12)
            self.assertAlmostEqual(np.rad2deg(np.max(abs(q[-1]))), 5.0)
            self.assertTrue((np.diff(q[:, 0]) >= -1e-12).all())
            if size > 2:
                self.assertEqual(r.mode, "spline")
                self.assertGreater(
                    np.linalg.norm(q[len(q) // 2] - q[-1] * q[len(q) // 2, 0] / q[-1, 0]), 1e-9
                )

    def test_wrong_start_or_import_denied(self):
        scene = Scene("", "", (), start=(0.0,) * 16)
        task = Task(scene, limits=CURRENT)
        route = SimpleNamespace(vertices=np.zeros((2, 7)), mode="direct", percent=50)
        p = trial_plan.proposal(task, [0.0, 0.0, 0.0], route, "fake")
        pose = Pose(scene.start, scene.openings)
        for change in [
            {"q": [0.02] * 16},
            {"robot": "bad"},
            {"table": {"edge_m": float("nan"), "height_m": 0}},
            {"schema": "tron2.simulation.v1"},
            {"pyr": []},
        ]:
            with self.assertRaises(ValueError):
                trial_plan.prepare(dict(p, **change), scene, "fake", pose)

    @skipUnless(find_spec("ruckig"), "reach extra")
    def test_custom_scene_complete_and_prefix(self):
        scene = Scene("", "", (), start=(0.0,) * 16, edge=0.223, height=-0.47)
        task = Task(scene, limits=CURRENT, offset=30)
        path = np.zeros((2, 7))
        path[-1, 2] = np.deg2rad(20)
        route = parameterize(path)[0].scaled(25)
        plan = trial_plan.proposal(task, [1, 2, 3], route, "fake")
        pose = Pose((np.deg2rad(0.9),) + (0.0,) * 6 + (0.01,) * 9, (8.0, 9.0))
        with patch.object(trial_plan, "World") as factory:
            world = factory.return_value
            world.fk.return_value = (np.zeros(3), None)
            cmd, summary = trial_plan.prepare(plan, scene, "fake", pose)
            self.assertAlmostEqual(summary["table_edge_m"], 0.223)
            self.assertEqual(summary["offset_mm"], 30)
            np.testing.assert_allclose(cmd[0], pose.q)
            np.testing.assert_allclose(cmd[-1, :7], path[-1], atol=1e-9)
            self.assertTrue(np.all(cmd[:, 7:] == pose.q[7:]))
            self.assertLess(np.max(abs(np.diff(cmd, axis=0))), np.deg2rad(0.2))
            _, summary = trial_plan.prepare(plan, scene, "fake", pose, trial_deg=10)
            self.assertAlmostEqual(summary["max_axis_deg"], 10.0)
            world.check.return_value = False
            with self.assertRaisesRegex(ValueError, "collision"):
                trial_plan.prepare(plan, scene, "fake", pose)
