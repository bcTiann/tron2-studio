"""Local regressions for LimX planning. Never send commands to a robot."""
import json
from threading import Event
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.client import Tron2OfficialClient
from tron2_pose_studio.station import movep
from tron2_pose_studio.station.isaac import Isaac, wire_command
from tron2_pose_studio.station.isaac_worker import unpack_rows


class MovePTests(TestCase):
    def setUp(self):
        self.task = Obj(side="right", shift=np.array([0, 0, -.042]), goal=np.eye(3),
                        target=lambda cm: np.array([.45, -.2, -.40]), scene=Obj(start=(0.,)*16))
        self.planner = movep.Planner("example.invalid", "/offline")
        self.tcp = (.45, -.2, -.358, 1., 0., 0., 0.)
        self.rows = np.zeros((601, 14))
        self.rows[:, 7] = np.linspace(0, .3, 601)
        self.planner.request = Mock(return_value=(0, self.rows))

    def test_right_arm_pose_and_playback(self):
        res = self.planner.solve(self.task, None, 50, Event())
        args = self.planner.request.call_args.args[0]
        self.assertEqual(args[:2], [1, 2.])
        np.testing.assert_allclose(args[16:], self.tcp)
        route = res["route"]
        self.assertEqual(route.mode, "MoveP")
        np.testing.assert_allclose(route.sample(np.arange(601)/300)[0], self.rows[:, 7:], atol=1e-12)
    def test_linear_and_point_routes_skip_studio_geometry(self):
        from tron2_pose_studio.station import diagnostics as d
        self.task.scene.openings = (95., 95.)
        self.task.limits = d.CURRENT
        pose = d.Pose(self.task.scene.start, self.task.scene.openings)
        for mode, group in (("MoveL", 3), ("MoveP", 1)):
            res = self.planner.solve(self.task, None, 50, Event(), mode)
            self.assertEqual(self.planner.request.call_args.args[0][0], group)
            self.assertEqual(res["route"].scaled(50).mode, mode)
            with patch.object(d, "World", side_effect=AssertionError):
                self.assertEqual(d.review(self.task, None, res["route"], pose), "checked")

    def test_cache_is_exact_and_separates_planners(self):
        planner = movep.Planner("example.invalid", "/offline")
        with patch.object(planner, "_exchange", return_value=(11, None)) as solve:
            for group, z in [(0, .1), (0, .1), (2, .1), (0, .101)]:
                planner.request([group, z], Event())
            self.assertEqual(solve.call_count, 3)

    def test_slow_move_p_offers_preview_only(self):
        from concurrent.futures import Future
        from tron2_pose_studio.station.app import Station
        p = Future()
        linear = Future()
        state = Obj(linear_due=1., linear_preview=None, pending=p, pool=Mock(), status="planning",
                    task=lambda: (self.task, None), movel=Mock(), percent=50, cancel=Event(),
                    planner="movep", route=None)
        state.pool.submit.return_value = linear
        self.assertFalse(Station.preview_linear(state, .7))
        state.pool.submit.assert_not_called()
        self.assertFalse(Station.preview_linear(state, 1.1))
        state.pool.submit.assert_called_once_with(state.movel.solve, self.task, None, 50, state.cancel, "MoveL")
        linear.set_result({"status": "ok"})
        self.assertTrue(Station.preview_linear(state, 2.))
        self.assertFalse(p.cancelled())
        self.assertIsNone(state.route)
        self.assertEqual(state.planner, "movep")

    def test_linear_failures(self):
        for code, status in ((11, "bound"), (9, "no_ik"), (13, "movel_wrist")):
            self.planner.request.return_value = code, None
            res = self.planner.solve(self.task, None, 50, Event(), "MoveL")
            self.assertEqual(res["status"], status)
            self.assertFalse(res["paths"])

    def test_failure_never_uses_studio(self):
        for code, status in ((11, "movep_iterations"), (7, "no_ik"), (-1, "movep_same"), (8, "movep_limit")):
            self.planner.request.return_value = code, None
            result = self.planner.solve(self.task, None, 50, Event())
            self.assertEqual(result["status"], status)
            self.assertFalse(result["paths"])

    def test_ws_command(self):
        client = Mock()
        client.request.return_value = {"data": {"result": "success"}}
        Tron2OfficialClient.move_p(client, "right", self.tcp, 2.)
        client.request.assert_called_once_with("request_movep",
            {"target_group": 1, "time": 2., "pos": list(self.tcp)})

    def test_ws_linear(self):
        client = Mock()
        client.request.return_value = {"data": {"result": "success"}}
        Tron2OfficialClient.move_l(client, "left", self.tcp, 2.)
        client.request.assert_called_once_with("request_movel", {"waypoints": [
            {"target_group": 0, "execution_duration": 2., "execution_speed": 0.,
             "execution_acc": 0., "blending_radius": 0., "poses": list(self.tcp)}]})

    def test_isaac_command(self):
        for mode in ("MoveP", "MoveL"):
            sim = Obj(tx=Mock(), transmit=Mock(), serial=5)
            Isaac.submit_pose(sim, "left", Obj(tcp=self.tcp, duration=2., mode=mode))
            msg = unpack_rows(json.loads(wire_command(sim.tx.submit.call_args.args[1])))
            self.assertEqual(msg, dict(id=6, method=mode, side="left", tcp=list(self.tcp), duration=2.))
