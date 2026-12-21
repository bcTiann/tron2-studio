"""Spatial, temporal and picking invariants of the real camera display."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio.station.cloud import Layer, filtered, layers
from tron2_pose_studio.station.vision import View, cloud_hit, pixel_rays


@skipUnless(find_spec("cv2"), "requires camera extra")
class CloudTests(TestCase):
    def setUp(self):
        self.depth = np.full((51, 51), 0.2, np.float32)
        self.frame = SimpleNamespace(
            rgb=np.zeros((51, 51, 3), np.uint8),
            depth=self.depth,
            timestamp_ns=1,
            depth_ns=1,
            matrix=np.array([[300., 0, 25], [0, 300., 25], [0, 0, 1]]),
        )
        self.view = View(self.frame, np.eye(4))

    def test_silhouette_outliers_no_fill_or_sensor_change(self):
        self.depth[:, 26:] = 0.4
        self.depth[3, 4] = 0.3
        self.depth[3, 7] = np.nan
        self.depth[4, 9] = 0
        orig = self.depth.copy()
        h = filtered(self.view, "left_wrist", None)
        np.testing.assert_array_equal(self.depth, orig)
        np.testing.assert_array_equal(h.disparity[[3, 3, 4], [4, 7, 9]], 0)
        np.testing.assert_allclose(h.disparity[10, 25:27], [5., 2.5], atol=1e-5)

    def test_stability_motion_occlusion_and_time_gap(self):
        h = filtered(self.view, "left_wrist", None)
        self.frame.depth_ns += 50_000_000
        self.depth.fill(0.202)
        self.depth[0, 0] = 0
        self.depth[20:, :] = 0.32
        out = filtered(self.view, "left_wrist", h)
        self.assertTrue(0.200 < 1 / out.disparity[5, 5] < 0.201)
        self.assertEqual(out.disparity[0, 0], 0)
        self.assertAlmostEqual(1 / out.disparity[40, 40], 0.32, places=5)
        for axis in ("translate", "rotate", "gap", "backwards"):
            self.view.transform = np.eye(4)
            if axis == "translate":
                self.view.transform[1, 3] += 0.02
            elif axis == "rotate":
                self.view.transform[:2, :2] = [[0, 1], [-1, 0]]
            else:
                self.frame.depth_ns = 400_000_001 if axis == "gap" else 0
            fresh = filtered(self.view, "left_wrist", h)
            self.assertAlmostEqual(1 / fresh.disparity[5, 5], 0.202, places=5)

    def test_nearby_detail_and_measured_picks(self):
        h = filtered(self.view, "left_wrist", None)
        self.frame.depth_ns += 40_000_000
        self.depth.fill(0.202)
        rays = pixel_rays(self.depth.shape, tuple(self.frame.matrix.ravel()), 1)
        near, _ = layers("left_wrist", self.view, None, 2, [(0, 0, .2)], None, h, rays)
        far, _ = layers("left_wrist", self.view, None, 2, [], None, h, rays)
        part = near["left_wrist/1"]
        self.assertGreater(len(part.points), len(far["left_wrist/2"].points))
        self.assertLess(part.size, far["left_wrist/2"].size)
        self.assertTrue(np.all(part.points[:, 2] < .201))
        np.testing.assert_allclose(part.measured[:, 2], self.depth[0, 0], atol=1e-6)
        cam = SimpleNamespace(fov=1, aspect=1, wxyz=[1, 0, 0, 0], position=[0, 0, 0], image_height=512)
        self.assertIsInstance(part, Layer)
        self.assertAlmostEqual(cloud_hit(cam, .5, .5, near, 2)[2], .202, places=5)
