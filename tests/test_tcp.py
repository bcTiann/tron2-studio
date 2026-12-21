"""Pose Studio input, reference frames and single-arm dispatch. No hardware I/O."""

import asyncio
from queue import SimpleQueue
from threading import Event, RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock

import numpy as np
from scipy.spatial.transform import Rotation

from tron2_pose_studio import prepare, studio


class ReferenceTest(TestCase):
    def test_horizontal_tool_approach_is_sdk_negative_z(self):
        for offset in (30, 42):
            xyz, wxyz = studio.parse_target("[0.42, 0.21, -0.3]", "0 0 0", offset)
            np.testing.assert_allclose(xyz, [0.42 - offset / 1000, 0.21, -0.3])
            rot = Rotation.from_quat(wxyz, scalar_first=True)
            np.testing.assert_allclose(rot.apply([0, 0, -1]), [1, 0, 0], atol=1e-10)

    def test_tool_pitch_yaw_roll_and_vertical_round_trip(self):
        for angles in ("90 77 -38", "37 62 12", "-90 10 55"):
            xyz, wxyz = studio.parse_target("0.42，0.21，-0.31", angles, 42)
            point, rotation = studio.reference_pose(xyz, wxyz, 42)
            np.testing.assert_allclose(point, [0.42, 0.21, -0.31])
            pitch, yaw, roll = map(float, angles.split())
            expected = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
            np.testing.assert_allclose(rotation.as_matrix(), expected.as_matrix(), atol=1e-8)
            other, quat = studio.parse_target(
                studio.vector_text(point), studio.orientation_text(rotation, 42), 42
            )
            np.testing.assert_allclose(other, xyz)
            self.assertAlmostEqual(abs(np.dot(wxyz, quat)), 1)

    def test_sdk_input_and_invalid_values(self):
        xyz, quat = studio.parse_target("0.5 0 0", "1 0 0 0", 0)
        np.testing.assert_allclose(xyz, [0.5, 0, 0])
        np.testing.assert_allclose(quat, [1, 0, 0, 0])
        for field in ("0 0 0 0", "0 1 1 0", "1 nan 0 0", "1 0 0"):
            with self.assertRaises(ValueError):
                studio.parse_target("0 0 0", field, 0)


class DispatchTest(TestCase):
    def setUp(self):
        self.app = app = studio.Studio.__new__(studio.Studio)
        app.lock = RLock()
        app.stop = Event()
        app.args = SimpleNamespace(read_only=False, offline=False, robot_id="test")
        app.moving = app.pending_ik = False
        app.epoch = app.revision = 1
        app.want_connection = True
        app.duration = SimpleNamespace(value=3)
        app.action_status = SimpleNamespace(content="")
        app.ik_status = SimpleNamespace(content="")
        app.jobs = SimpleQueue()
        app.live_tcp = None
        app.ghost = app.live = studio.OFFLINE_POSE
        app.ik = Mock()
        app.ik.pose.return_value = (np.zeros(3), [1, 0, 0, 0])
        app.move_axes = Mock()
        app.update_buttons = Mock()
        app.selected = SimpleNamespace(value=studio.OPENPI)
        app.arm = SimpleNamespace(options=["L", "R"], value="L")
        app.reference = SimpleNamespace(value="SDK TCP")

    def test_single_arm_merges_latest_measured_other_arm_then_checks_path(self):
        fresh = studio.Pose.read([*prepare._OPENPI_READY, 0.1, 0.2], [25, 80])
        for side, axes in studio.ARM_AXES.items():
            job = studio.Job(side, (self.app.ghost,), 3, 1)
            self.app.run_job(Mock(), job, self.app.live, lambda: fresh, Mock())
            goal = list(fresh.q[:14])
            goal[axes] = self.app.ghost.q[axes]
            self.app.ik.check_move_j.assert_called_with(fresh.q, goal, (0.25, 0.8))
            self.assertEqual(self.app.move_axes.call_args.args[3], tuple(goal))

    def test_rejected_path_does_not_dispatch(self):
        job = studio.Job("left", (self.app.ghost,), 3, 1)
        self.app.ik.check_move_j.side_effect = RuntimeError("collision")
        with self.assertRaises(studio.JobStopped):
            self.app.run_job(Mock(), job, self.app.live, lambda: self.app.live, Mock())
        self.app.move_axes.assert_not_called()

    def test_edit_invalidates_open_confirm_and_bad_input_keeps_dispatch_blocked(self):
        event = MagicMock()
        self.app.confirm(event, "left")
        submit = event.client.gui.add_button.return_value.on_click.call_args.args[0]
        self.app.position = SimpleNamespace(value="0 0 0")
        self.app.orientation = SimpleNamespace(value="0 0 0 0")
        asyncio.run(self.app.solve_input(event))
        submit(None)
        self.assertTrue(self.app.pending_ik)
        self.assertTrue(self.app.jobs.empty())
        self.app.confirm(event, "left")
        self.assertEqual(event.client.gui.add_modal.call_count, 1)
