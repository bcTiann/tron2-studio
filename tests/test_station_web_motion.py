"""Browser path confirmation and link ownership without network access."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.station import web_motion as web


class WebPathTests(TestCase):
    def setUp(self):
        self.flow = web.WebMotion()
        self.flow.controller = "ST_DEVED"
        self.flow.next_probe = float("inf")
        args = SimpleNamespace(
            enable_motion=True, robot_id="test", robot_host="example.invalid", robot_port=5000
        )
        link = SimpleNamespace(
            args=args,
            owner="a",
            busy=False,
            demo=False,
            present=lambda uid: uid == "a",
            epoch=5,
            web_job=None,
            latest=None,
        )
        self.vertices = np.zeros((4, 7))
        self.vertices[1, 4] = 1.2
        self.vertices[-1, 0] = 0.2
        route = SimpleNamespace(vertices=self.vertices, duration=3.25, percent=40, mode="spline")
        scene = SimpleNamespace(
            start=(0,) * 16,
            openings=(0, 0),
            obstacles=(),
            edge=0.25,
            height=-0.48,
            table_enabled=True,
            table_yaw=0.0,
        )
        task = SimpleNamespace(side="left", scene=scene, offset=42, pyr=(0, 0, 0), limits=CURRENT)
        self.s = SimpleNamespace(
            link=link,
            scene=scene,
            side="left",
            task=lambda: (task, [20, 0, 20]),
            route=route,
            peers={"a": 1},
            dual=False,
            index=0,
            revision=2,
            percent=40,
            page="workspace",
            source="feedback",
            dragging=False,
            execution=None,
            diagnostics=Mock(),
        )
        self.s.diagnostics.preflight.return_value = {"status": "checked"}

    def review(self):
        with patch.object(web, "World") as world:
            world.return_value.fk.side_effect = lambda row: (row[:3], None)
            self.flow.action(self.s, "a", ["review", [2, 40]])
        preview = self.flow.state(self.s)["review"]
        self.assertEqual(preview["distance"], 20)
        self.assertEqual(preview["seconds"], 3.25)
        self.assertEqual(preview["percent"], 40)
        self.assertIsNone(self.s.link.web_job)
        return ["confirm", preview["token"]]

    def test_full_curve_once_and_cancel(self):
        confirm = self.review()
        self.flow.action(self.s, "a", confirm)
        job = self.s.link.web_job
        np.testing.assert_array_equal(job.plan["waypoints"], self.vertices)
        self.assertEqual(job.plan["percent"], 40)
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.flow.action(self.s, "a", "stop")
        self.assertTrue(job.cancel.is_set())

    def test_move_p_preserves_pose_instead_of_dispatching_two_vertices_as_move_j(self):
        self.s.route.mode = "MoveP"
        self.s.route.vertices = self.vertices[[0, -1]]
        self.s.route.tcp = (0.45, 0.2, -0.35, 1., 0., 0., 0.)
        confirm = self.review()
        self.assertEqual(self.flow.review[2]["method"], "MoveP")
        self.flow.action(self.s, "a", confirm)
        job = self.s.link.web_job
        self.assertEqual(job.method, "MoveP")
        client = Mock()
        with patch.object(web, "sleep"):
            job.move(client, SimpleNamespace(q=self.s.scene.start))
        client.move_p.assert_called_once_with("left", list(self.s.route.tcp), 3.25)
        client.move_j.assert_not_called()

    def test_move_l_preserves_pose_instead_of_dispatching_two_vertices_as_move_j(self):
        self.s.route.mode = "MoveL"
        self.s.route.vertices = self.vertices[[0, -1]]
        self.s.route.tcp = (0.45, 0.2, -0.35, 1., 0., 0., 0.)
        confirm = self.review()
        self.assertEqual(self.flow.review[2]["method"], "MoveL")
        self.flow.action(self.s, "a", confirm)
        job = self.s.link.web_job
        self.assertEqual(job.method, "MoveL")
        client = Mock()
        with patch.object(web, "sleep"):
            job.move(client, SimpleNamespace(q=self.s.scene.start))
        client.move_l.assert_called_once_with("left", list(self.s.route.tcp), 3.25)
        client.move_j.assert_not_called()

    def test_cancel_review(self):
        confirm = self.review()
        self.flow.action(self.s, "a", "cancel")
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.assertIsNone(self.s.link.web_job)

    def test_change_speed_or_path(self):
        confirm = self.review()
        self.s.route = SimpleNamespace(**vars(self.s.route))
        self.s.route.percent = 20
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)

    def test_new_revision_or_missing_feedback(self):
        confirm = self.review()
        self.s.revision += 1
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.s.revision = 2
        confirm = self.review()
        self.s.diagnostics.preflight.return_value = {"status": "stale"}
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)

    def test_no_motion_from_other_client_or_monitor(self):
        confirm = self.review()
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "other", confirm)
        self.s.link.args.enable_motion = False
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.assertFalse(self.flow.ready(self.s))
        self.assertIsNone(self.s.link.web_job)

    def test_disconnected_viewer_cancels_job(self):
        self.flow.action(self.s, "a", self.review())
        job = self.flow.job
        self.flow.reset()
        self.assertTrue(job.cancel.is_set())

    def test_residual_uses_feedback_not_command(self):
        self.flow.action(self.s, "a", self.review())
        job = self.flow.job
        job.log.update(result="stream_complete", end_error_deg=0)
        self.flow.finished(self.s, 4, job)
        self.assertEqual(self.flow.phase, "running")
        self.flow.finished(self.s, 5, job)
        self.assertEqual(self.s.source, "frozen")
        self.assertFalse(self.flow.ready(self.s))
        self.s.source = "feedback"
        self.s.link.latest = SimpleNamespace(pose=SimpleNamespace(q=[0.19] + [0] * 15))
        self.flow.synced(self.s)
        self.assertAlmostEqual(self.flow.residual, np.rad2deg(0.01))

    def test_locked_controller_never_sends(self):
        self.flow.action(self.s, "a", self.review())
        args = self.s.link.args
        with (
            TemporaryDirectory() as tmp,
            patch.object(web, "TrialClient"),
            patch.object(web, "preflight"),
            patch.object(web, "prepare", return_value=(None, {})),
            patch.object(web, "check_unlocked", side_effect=ValueError("locked")),
            patch.object(web, "run_stream") as stream,
        ):
            args.reach_cache = Path(tmp)
            self.flow.job.execute(args)
            stream.assert_not_called()
            self.assertEqual(self.flow.job.log["error"], "locked")

    def test_held_review_has_one_conditional_release(self):
        self.flow.controller = "ST_HOLDING"
        confirm = self.review()
        self.assertTrue(self.flow.state(self.s)["review"]["release"])
        self.flow.action(self.s, "a", confirm)
        job = self.flow.job
        client = Mock()
        with (
            patch.object(web, "controller_state", side_effect=["ST_HOLDING", "ST_DEVED"]),
            patch.object(web, "check_unlocked"),
        ):
            job.start_controller(client, self.s.link.args)
        client.release_once.assert_called_once_with()
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)

    def test_new_hold_invalidates_confirmation(self):
        confirm = self.review()
        self.flow.controller = "ST_HOLDING"
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.assertIsNone(self.s.link.web_job)

    def test_movej_once_without_servo(self):
        job = web.PathJob({"waypoints": [[0] * 7, [0.15] * 7]}, None, 0.001)
        client = Mock()
        with (
            patch.object(job, "direct_target", return_value=[0.15] * 14),
            patch.object(web, "run_stream") as stream,
        ):
            job.move(client, None)
            client.move_j.assert_called_once_with([0.15] * 14, 0.001)
            stream.assert_not_called()
        self.assertEqual(job.method, "MoveJ")
        self.assertEqual(job.log["motion_attempts"], 1)

    def test_servo_keeps_waypoints(self):
        confirm = self.review()
        self.flow.action(self.s, "a", confirm)
        self.assertEqual(self.flow.job.method, "ServoJ")
        np.testing.assert_array_equal(self.flow.job.plan["waypoints"], self.vertices)

    def test_pending_preview_cannot_run_after_disconnect(self):
        from tron2_pose_studio.presets import Pose
        from tron2_pose_studio.reach.world import Scene

        self.s.scene = Scene("", "", ())
        self.s.link.latest = Mock(verified=True, pose=Pose(self.s.scene.start, self.s.scene.openings))
        self.s.link.stable = self.s.link.args.bundle = True
        self.s.editors, self.s.inspector = set(), None
        self.s.vision, self.s.program = Mock(inspect=False), Mock(preview=False)
        self.s.pool = Mock()
        self.s.target = Mock(offset=42)
        self.flow.action(self.s, "a", ["preset", "park"])
        future = self.flow.pending[0]
        self.flow.disconnect()
        self.flow.planned(self.s, future)
        self.assertIsNone(self.flow.review)
        self.assertIsNone(self.s.link.web_job)

    def test_home_uses_no_path_or_geometry_and_waits_for_idle(self):
        self.s.route = None
        self.s.source = "frozen"
        self.s.diagnostics.preflight.side_effect = AssertionError("Home must not require a trajectory")
        self.flow.action(self.s, "a", ["preset", "home"])
        details = self.flow.review[2]
        self.assertEqual(details["method"], "Home")
        self.assertNotIn("percent", details)
        self.flow.action(self.s, "a", ["confirm", details["token"]])
        args = self.s.link.args
        job = self.flow.job
        with (
            TemporaryDirectory() as tmp,
            patch.object(web, "TrialClient") as factory,
            patch.object(web, "preflight") as preflight,
            patch.object(web, "check_unlocked"),
            patch.object(
                web,
                "controller_info",
                side_effect=[
                    {"sn": "test", "robot_state": "ST_DEVED"},
                    {"sn": "test", "robot_state": "ST_IDLE"},
                ],
            ) as poll,
            patch.object(web, "run_stream") as stream,
        ):
            client = factory.return_value
            client.home_once.return_value = {"result": "success", "action": "home"}
            args.reach_cache = Path(tmp)
            job.execute(args)
            client.home_once.assert_called_once_with()
            client.move_j.assert_not_called()
            preflight.assert_not_called()
            stream.assert_not_called()
            self.assertEqual(poll.call_count, 2)
            self.assertEqual(job.log["result"], "home_idle")
        self.flow.finished(self.s, 5, job)
        self.assertEqual(self.flow.phase, "syncing")
        self.s.source = "feedback"
        self.flow.synced(self.s)
        self.assertEqual(self.flow.phase, "homed")
        self.assertIsNone(self.flow.residual)

    def test_home_cancel_new_hold_and_old_zero_do_not_send(self):
        self.flow.action(self.s, "a", ["preset", "home"])
        confirm = ["confirm", self.flow.review[2]["token"]]
        self.flow.controller = "ST_HOLDING"
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", confirm)
        self.flow.action(self.s, "a", ["preset", "home"])
        self.assertTrue(self.flow.review[2]["release"])
        self.flow.action(self.s, "a", "cancel")
        with self.assertRaises(ValueError):
            self.flow.action(self.s, "a", ["preset", "zero"])
        self.assertIsNone(self.s.link.web_job)
