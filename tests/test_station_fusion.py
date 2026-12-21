"""Hardware-independent regression tests for live RGB-D display and picking."""

from importlib.util import find_spec
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from tron2_pose_studio.station.cloud import Layer
from tron2_pose_studio.station.depth_history import Stabilizer, median5
from tron2_pose_studio.station.fusion import Surface, combine, native_layers, pattern, texture
from tron2_pose_studio.station.rgbd import LiveFrame, SensorDepth
from tron2_pose_studio.station.vision import View, cloud_hit, pixel_rays


@skipUnless(find_spec("cv2"), "requires camera extra")
class FusionTests(TestCase):
    def setUp(self):
        self.z = np.full((64, 64), 310, np.uint16)
        self.K = np.array([[160., 0, 32], [0, 160., 32], [0, 0, 1]])
        self.meta = dict(name="left_wrist", depth_t=1, k=list(self.K.ravel()), rot=list(np.eye(3).ravel()),
                         trans=[0., 0., 0.], w=64, h=64)
        self.pose = np.eye(4)
        self.filter = Stabilizer()
        self.addCleanup(self.filter.close)
        sdk = patch("tron2_pose_studio.station.depth_history.library", return_value=None)
        sdk.start()
        self.addCleanup(sdk.stop)

    def step(self):
        self.meta["depth_t"] += 33_333_333
        return self.filter.update(self.meta, self.z.copy(), self.pose)

    def view(self, rgb=15):
        sensor = SensorDepth(raw=self.z, matrix=self.K, shape=self.z.shape, meta=self.meta)
        frame = LiveFrame(sensor=sensor, display=self.z.copy(), depth_ns=self.meta["depth_t"],
                          matrix=self.K, moving=False, rgb=np.full((64, 64, 3), rgb, np.uint8))
        return View(frame, self.pose)

    def test_median_matches_reference(self):
        stack = np.random.default_rng(4).integers(0, 1100, (5, 49, 60), dtype=np.uint16)
        stack[1:3, :8] = 0
        np.testing.assert_array_equal(median5(stack), np.median(stack, axis=0))

    def test_dropouts_never_become_measurements(self):
        for _ in range(5):
            self.step()
        self.z[32, 32] = 0
        v = self.view()
        v.frame.display = self.step()
        self.assertEqual(v.frame.display[32, 32], 310)
        self.assertEqual(v.frame.depth[32, 32], 0)
        rays = pixel_rays(self.z.shape, tuple(self.K.ravel()), 1)
        parts, _ = native_layers("left_wrist", v, None, 1, [], None, rays)
        layer = parts["left_wrist/2"]
        i = np.argmin(np.linalg.norm(layer.points[:, :2], axis=1))
        self.assertTrue(np.isnan(layer.measured[i]).all())
        camera = Obj(fov=1., aspect=1., position=[0, 0, 0], wxyz=[1, 0, 0, 0], image_height=640)
        with self.assertRaises(ValueError):
            cloud_hit(camera, .5, .5, parts, 1)
        with self.assertRaises(ValueError):
            v.pick(.5, .5)
        for _ in range(4):
            latest = self.step()
        self.assertEqual(latest[32, 32], 0)

    def test_motion_and_reveal_do_not_drag_old_surface(self):
        for _ in range(6):
            self.step()
        for level in (190, 355, 0, 240):
            self.z[10:54, 10:54] = level
            self.assertEqual(self.step()[32, 32], level)
        self.pose[0, 3] = .01
        self.z[:] = 199
        np.testing.assert_array_equal(self.step(), self.z)
        self.assertTrue(self.filter.moving)
        self.assertFalse(self.filter.frames)

    def test_duplicate_gap_and_regression(self):
        for _ in range(5):
            self.step()
        self.assertIs(self.filter.update(self.meta, self.z, self.pose), self.filter.last)
        for delay in (310_000_000, -200_000_000):
            self.meta["depth_t"] += delay
            self.z += 1
            np.testing.assert_array_equal(self.step(), self.z)
            self.assertEqual(len(self.filter.frames), 1)

    def test_occlusion_and_native_measurement(self):
        v = self.view()
        self.meta["trans"][0] = -.05
        self.z[32, 58] = 180
        v.frame.sensor.depth = np.full((64, 64), .18, np.float32)
        visible, _ = texture(np.array([[0, 0, .31], [0, 0, .18]], np.float32), v)
        self.assertEqual(visible.tolist(), [False, True])
        self.assertIs(pattern((64, 64), 2), pattern((64, 64), 2))

    def test_overlap_skips_stale_conflicting_and_missing_observations(self):
        p = np.array([[0, 0, .31]], np.float32)
        source = Layer(p, np.array([[15, 15, 15]], np.uint8), p.copy(), .002)
        parts = {"head/2": source}
        def view_surface(rgb):
            return Surface(self.pose, self.K, 1, False, np.full_like(self.z, 312, dtype='f'),
                           np.full_like(self.z, 255, dtype=np.uint8), self.view(rgb))
        src, wrist = view_surface(15), view_surface(29)
        def merged():
            return combine(parts, {"head": src, "left_wrist": wrist})["head/2"]
        self.assertGreater(merged().colors[0, 0], 15)
        self.assertGreater(merged().points[0, 2], p[0, 2])
        np.testing.assert_array_equal(merged().measured, p)
        wrist.stamp += 210_000_000
        np.testing.assert_array_equal(merged().colors, source.colors)
        wrist.stamp = 1
        wrist.observed[:] = 90
        np.testing.assert_array_equal(merged().points, p)
        np.testing.assert_array_equal(merged().colors, source.colors)
        wrist.observed[:] = 310
        self.z[:] = 0
        np.testing.assert_array_equal(merged().colors, source.colors)
