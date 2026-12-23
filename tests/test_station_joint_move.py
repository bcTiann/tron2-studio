"""Direct hardware joint-mode regression tests. No controller or socket."""

from concurrent.futures import Future
from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, World
from tron2_pose_studio.station.sources import Sources
from tron2_pose_studio.station.target import Target
from tron2_pose_studio.station.web_motion import WebMotion


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires the local model and planning")
class JointMoveTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.scene = Scene.load(args.collision_xml, cal)

    def setUp(self):
        from tron2_pose_studio.station.app import Station

        s = self.s = Station.__new__(Station)
        s.scene = self.scene
        s.page, s.side, s.source = "workspace", "right", "feedback"
        s.target, s.partner = Target(self.scene.height), Target(self.scene.height)
        s.limits = CURRENT
        s.dual = s.dragging = False
        s.auto = True
        s.percent, s.revision, s.index = 50, 0, 0
        s.result = s.pinned = s.pending = s.execution = None
        s.cancel = Event()
        s.diagnostics, s.view, s.pool, s.survey = Mock(), Mock(), Mock(), Mock()
        s.diagnostics.preflight.return_value = {"status": "no_path", "aligned": True}
        s.program, s.vision = Mock(preview=False), Mock(inspect=False, fps=30)
        s.peers = s.access = {"a": True}
        s.editors = set()
        args = SimpleNamespace(bundle=True, enable_motion=True, studio_sources=True)
        f = Mock(verified=True, pose=Pose(s.scene.start, s.scene.openings))
        s.link = Mock(args=args, owner="a", busy=False, stable=True, demo=False, latest=f, web_job=None)
        s.sources = Sources(args, s.scene, Mock())
        s.sources.current = "robot"
        s.motion = WebMotion()
        s.motion.controller = "ST_DEVED"
        s.motion.next_probe = float("inf")

    def click(self):
        s = self.s
        s.sources.action(s, "a", [0, "motion", ["moveJ", s.revision]])
        return s.link.web_job

    def test_separation_has_explicit_confirmation_and_preserves_selected_path(self):
        from dataclasses import replace
        from tron2_pose_studio.station.timing import parameterize

        s = self.s
        s.link.args.robot_id = "test"
        s.inspector = None
        s.status = "ok"
        s.diagnostics.preflight.return_value = {"status": "checked", "aligned": True}
        for dual in (False, True):
            s.dual = dual
            start = np.array(s.scene.start[:14] if dual else s.scene.start[7:14])
            s.route = replace(parameterize([start, start + .01])[0].scaled(50), mount_pairs=((4, 50),))
            def request(action, arg):
                s.sources.action(s, "a", [0, "motion", [action, arg]])
            request("run", s.revision)
            self.assertIsNone(s.link.web_job)
            r = s.sources.control(s, s.motion.state(s))["mountReview"]
            self.assertEqual(r["method"], "ServoJ")
            request("cancelExit", r["token"])
            request("confirmExit", r["token"])
            self.assertIsNone(s.link.web_job)
            request("run", s.revision)
            request("confirmExit", r["token"])
            self.assertIsNone(s.link.web_job)
            token = s.motion.review[2]["token"]
            request("confirmExit", token)
            job = s.link.web_job
            self.assertEqual(job.method, "ServoJ")
            self.assertEqual(job.mount_pairs, s.route.mount_pairs)
            np.testing.assert_array_equal(job.plan["waypoints"], s.route.vertices)
            s.link.web_job = None
            s.link.busy = False
            request("confirmExit", token)
            self.assertIsNone(s.link.web_job)
            s.motion.reset()

    def test_no_route_exact_angles_one_request_with_fresh_other_arm(self):
        s = self.s
        s.edit_arm_goal(["right", 0, 1.234567])
        self.assertIsNone(s.auto_due)
        self.assertIsNone(s.route)
        s.pool.submit.assert_not_called()
        job = self.click()
        self.assertEqual(job.method, "MoveJ")
        q = list(s.scene.start)
        q[0] += 0.002
        client = Mock()
        with patch("tron2_pose_studio.station.web_motion.sleep"):
            job.move(client, Pose(q, s.scene.openings))
        q[7] = np.deg2rad(1.234567)
        client.move_j.assert_called_once_with(q[:14], job.seconds)
        client.servo_j.assert_not_called()

    def test_no_wrist_projection_or_local_target_limit(self):
        s = self.s
        for j, value in [(5, 39.7), (6, -65.25), (0, 150.125)]:
            s.edit_arm_goal(["right", j, value])
        desired = np.array(s.scene.start)
        desired[[12, 13, 7]] = np.deg2rad([39.7, -65.25, 150.125])
        self.assertFalse(CURRENT.accepts(desired))
        job = self.click()
        with patch.object(World, "check_contacts", return_value=True) as contacts:
            goal = job.direct_target(s.link.latest.pose)
        contacts.assert_called_once()
        np.testing.assert_array_equal(goal, desired[:14])

    def test_detected_collision_blocks_before_movej(self):
        s = self.s
        s.edit_arm_goal(["right", 1, -30])
        job, client = self.click(), Mock()
        with (
            patch.object(World, "check_contacts", return_value=False),
            self.assertRaisesRegex(ValueError, "blocked"),
        ):
            job.move(client, s.link.latest.pose)
        client.move_j.assert_not_called()

    def test_no_stale_commands_or_implicit_release(self):
        s = self.s
        s.edit_arm_goal(["right", 2, 5])
        s.sources.real_action(s, "moveJ", s.revision - 1)
        s.sources.real_action(s, "run", s.revision)
        self.assertIsNone(s.link.web_job)
        s.link.stable = False
        self.assertIsNone(self.click())
        s.link.stable = True
        s.motion.controller = "ST_HOLDING"
        self.assertIsNone(self.click())
        s.motion.controller = "ST_DEVED"
        s.link.args.enable_motion = False
        self.assertIsNone(self.click())
        s.link.args.enable_motion = True
        s.target.tcp[0] += 0.01
        self.assertIsNone(self.click())

    def test_dual_requires_two_explicit_arms_in_protocol_order(self):
        s = self.s
        s.dual = True
        s.edit_arm_goal(["right", 1, -33.4])
        self.assertIsNone(self.click())
        s.side = "left"
        s.target, s.partner = s.partner, s.target
        s.invalidate()
        s.edit_arm_goal(["left", 1, 17.9])
        job = self.click()
        desired = np.array(s.scene.start[:14])
        desired[[1, 8]] = np.deg2rad([17.9, -33.4])
        np.testing.assert_array_equal(job.plan["waypoints"][-1], desired)
        s.pool.submit.assert_not_called()

    def outside(self, axis, degrees):
        from tron2_pose_studio.station.diagnostics import Diagnostics

        s = self.s
        q = np.array(s.scene.start)
        q[axis : axis + len(degrees)] = np.deg2rad(degrees)
        pose = Pose.read(q, (23.0, 89.0))
        s.link.latest.pose = pose
        s.link.latest.version = (2, 8, 7)
        s.status, s.source = "syncing", "frozen"
        s.sync()
        self.assertEqual(s.status, "invalid_start")
        self.assertFalse(CURRENT.accepts(pose.q))
        s.diagnostics = Diagnostics(".")
        self.assertEqual(s.diagnostics.preflight(s)["status"], "limits")
        self.assertFalse(s.motion.ready(s))
        return pose

    def preset(self, key):
        s = self.s
        state = s.sources.control(s, s.motion.state(s))
        self.assertTrue(state["outsideLimits"])
        self.assertTrue(state["canPreset"])
        future = s.pool.submit.return_value = Future()
        s.post = Mock()
        s.sources.action(s, "a", [0, "motion", [key, s.revision]])
        fn, *args = s.pool.submit.call_args.args
        self.assertEqual(args[0].start, s.link.latest.pose.q)
        self.assertEqual(args[0].openings, s.link.latest.pose.claws)
        future.set_result(fn(*args))
        s.apply("presetPlanned", future, None)
        self.assertIsNotNone(s.link.web_job, s.motion.error)
        return s.link.web_job

    def test_wrist_outside_profile_prepare_movej(self):
        from tron2_pose_studio.station.quick_poses import GOALS

        pose = self.outside(5, [-40, 52])
        job = self.preset("prepare")
        self.assertEqual(job.method, "MoveJ")
        client = Mock()
        with patch("tron2_pose_studio.station.web_motion.sleep"):
            job.move(client, pose)
        client.move_j.assert_called_once_with(list(GOALS["prepare"]), job.seconds)
        client.servo_j.assert_not_called()

    def test_wrist_outside_profile_park_with_detour(self):
        from tron2_pose_studio.station.quick_poses import GOALS, prepare_preset

        pose = self.outside(5, [-40, 52])
        job = self.preset("park")
        if job.method == "MoveJ":
            np.testing.assert_array_equal(job.direct_target(pose), GOALS["park"])
        else:
            commands, _ = prepare_preset(job.plan, job.scene, pose)
            np.testing.assert_allclose(commands[0], pose.q, atol=1e-10)
            np.testing.assert_allclose(commands[-1, :14], GOALS["park"], atol=1e-10)
            self.assertTrue(np.all(commands[:, 14:] == pose.q[14:]))

    def test_use_start_and_single_edit_keep_raw_other_joints(self):
        s = self.s
        pose = self.outside(13, [-93])
        s.edit_arm_goal(["right", "start", None])
        np.testing.assert_array_equal(s.pinned, pose.q[7:14])
        s.edit_arm_goal(["right", 0, 1.25])
        job = self.click()
        np.testing.assert_array_equal(job.plan["waypoints"][-1][1:], pose.q[8:14])
        s.pool.submit.assert_not_called()

    def test_outside_does_not_enable_stale_or_read_only_commands(self):
        s = self.s
        self.outside(8, [12])
        s.link.latest.fresh.return_value = False
        self.assertFalse(s.motion.can_preset(s))
        s.link.latest.fresh.return_value = True
        s.link.args.enable_motion = False
        self.assertFalse(s.motion.can_preset(s))

    def test_reject_invalid_values(self):
        for v in [float("nan"), float("inf"), True, "22"]:
            with self.assertRaises(ValueError):
                self.s.edit_arm_goal(["right", 0, v])
