"""The display may denoise depth. Pixel picking must retain the sensor observation."""
import base64
import unittest
from types import SimpleNamespace

import numpy as np

from tron2_pose_studio.station.camera_edit import camera_packet
from tron2_pose_studio.station.rgbd import LiveFrame, SensorDepth
from tron2_pose_studio.station.vision import View


class ProfileDepthTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[12., 0., 6.], [0., 12., 6.], [0., 0., 1.]])
        meta = dict(name="head", k=self.k.ravel().tolist(), w=12, h=12,
                    rot=np.eye(3).ravel().tolist(), trans=[0.,0.,0.], t=900000, depth_t=800000)
        measured = np.full((12,12), 550, np.uint16)
        sensor = SensorDepth(meta=meta, raw=measured, matrix=self.k, shape=measured.shape)
        self.frame = LiveFrame(sensor=sensor, display=np.full_like(measured, 545),
                               matrix=self.k, rgb=np.zeros((12,12,3),np.uint8), timestamp_ns=meta['t'])
        self.view = View(self.frame, np.eye(4))

    def packet(self):
        packet = camera_packet(self.view, None)
        return np.frombuffer(base64.b64decode(packet["z"]), "<u2").reshape(-1,packet["cols"])

    def test_filtered_display_keeps_exact_click_depth(self):
        self.assertTrue(np.all(self.packet() == 545))
        self.assertAlmostEqual(self.view.pick(.5, .5)[2], .550, places=5)

    def test_drop_spike_and_preserve_missing(self):
        self.frame.display[6,6] = 900
        self.frame.display[3,3] = 0
        z = self.packet()
        self.assertEqual(z[6,6], 0)
        self.assertEqual(z[3,3], 0)
        self.assertEqual(self.frame.sensor.raw[6,6],550)

    def test_motion_bypass(self):
        self.frame.display = self.frame.sensor.raw
        self.assertTrue(np.all(self.packet() == 550))

    def test_simulator_no_filter_or_fabricated_depth(self):
        mm = np.full((12,12), 440, np.uint16)
        mm[6,6] = 0
        view = View(SimpleNamespace(rgb=self.frame.rgb, depth=mm, rays=np.zeros((12,12,3)),
                                    matrix=self.k, timestamp_ns=900000), np.eye(4))
        packet = camera_packet(view, SimpleNamespace(distortion=np.zeros(5)))
        self.assertEqual(base64.b64decode(packet["z"]), mm.tobytes())
