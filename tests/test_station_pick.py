"""Picking uses measured depth and evaluated samples only."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from tron2_pose_studio.cli import parse_options
from tron2_pose_studio.station.isaac import CameraView
from tron2_pose_studio.station.mapview import sample_hit
from tron2_pose_studio.station.scene import Viewport
from tron2_pose_studio.station.target import Target
from tron2_pose_studio.station.vision import View, Vision, cloud_hit


class PickTests(TestCase):
    def setUp(self):
        self.v = Vision(parse_options(["--offline", "--studio"]), None, Mock(), Mock())
        self.addCleanup(self.v.close)
        self.cam = SimpleNamespace(
            position=np.zeros(3), wxyz=[1, 0, 0, 0], image_height=500, aspect=2.0, fov=np.pi / 2
        )

    def test_ray_selects_front_surface_not_background(self):
        clouds = {"head": np.array([[0, 0, 1.2], [0, 0, -0.2], [0, 0, 0.5], [0.5, 0.25, 0.5]])}
        np.testing.assert_allclose(cloud_hit(self.cam, 0.5, 0.5, clouds, 1), [0, 0, 0.5])
        np.testing.assert_allclose(cloud_hit(self.cam, 0.75, 0.75, clouds, 1), [0.5, 0.25, 0.5])
        with self.assertRaises(ValueError):
            cloud_hit(self.cam, 0.02, 0.02, clouds, 1)

    def test_ray_follows_view(self):
        r = Rotation.from_euler("y", 90, degrees=True)
        self.cam.wxyz = r.as_quat(scalar_first=True)
        self.cam.position = [1, 2, 3]
        points = np.array([[1, 2, 3.2], [1.5, 2, 3]])
        np.testing.assert_allclose(cloud_hit(self.cam, 0.5, 0.5, {"head": points}, 2), points[1])

    def test_previous_rgb_frame_and_switch(self):
        for i in (1, 2):
            self.v.serial = i
            f = SimpleNamespace(depth=np.array([[0.25 * i, 0]]), matrix=np.eye(3))
            self.v.views = {"head": View(f, np.eye(4))}
            self.v.remember({})
        np.testing.assert_allclose(self.v.surface(None, "head", 1, 0, 0), [0, 0, 0.25])
        with self.assertRaises(ValueError):
            self.v.surface(None, "head", 2, 0.8, 0)
        self.v.close()
        with self.assertRaises(ValueError):
            self.v.surface(None, "head", 1, 0, 0)

    def test_isaac_depth_uses_captured_rays(self):
        f = SimpleNamespace(
            depth=np.array([[200]], np.uint16), matrix=np.eye(3), rays=np.array([[[1.0, 2.0, 1.0]]])
        )
        self.v.views = {"right_wrist": CameraView(f, np.eye(4))}
        self.v.remember({})
        np.testing.assert_allclose(self.v.surface(None, "right_wrist", 0, 0, 0), [0.2, 0.4, 0.2])

    def test_grid_hits_and_misses(self):
        def hit(points, radius):
            return sample_hit(np.array(points), radius, [0, 0, 0], [0, 0, 1], 0.001)

        self.assertEqual(hit([[0, 0, 2], [0, 0, 1]], 0.002), 1)
        self.assertEqual(hit([[0.007, 0, 1]], 0.002), 0)
        self.assertIsNone(hit([[0.009, 0, 1], [0, 0, -1]], 0.002))
        self.assertEqual(hit([[0.012, 0, 1]], [0.02, 0.02]), 0)
        self.assertIsNone(hit([[0.025, 0, 1]], [0.02, 0.02]))

    def test_closeups_do_not_edit_target(self):
        t = Target(-0.48)
        original = t.goal()
        for name in ("graspTop", "graspSide", "toolView", "closeGoal", "closeHand"):
            hand = np.array([0.2, -0.3, 0.1]) if name == "closeHand" else None
            Viewport.closeup(self.cam, name, t, hand)
            np.testing.assert_allclose(self.cam.look_at, t.grasp if hand is None else hand)
            self.assertGreater(
                np.linalg.norm(np.cross(self.cam.position - self.cam.look_at, self.cam.up_direction)), 0.2
            )
            self.assertEqual(original, t.goal())

    def test_tips_stay_above_target_when_hand_points_down(self):
        t = Target(-0.48)
        t.edit([40, 10, 2, 90, 0, 0])
        Viewport.closeup(self.cam, "toolView", t)
        self.assertGreater(self.cam.position[2], t.grasp[2] + 0.1)
        self.assertTrue(np.isfinite(self.cam.position).all())

    def test_visible_cloud_only(self):
        v = self.v
        v._publish_cloud({"head": (np.array([[0.0, 0.0, 0.5]]), np.zeros((1, 3), np.uint8))})
        index = v.cloud_id
        np.testing.assert_allclose(v.surface(self.cam, "cloud", index, 0.5, 0.5), [0, 0, 0.5])
        v.action("cloud", None)
        with self.assertRaises(ValueError):
            v.surface(self.cam, "cloud", index, 0.5, 0.5)
