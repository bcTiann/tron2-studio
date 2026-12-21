"""RGB-D density and independent camera/point cloud delivery."""

from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from tron2_pose_studio.cli import parse_options
from tron2_pose_studio.station.vision import View, Vision


class DensityTests(TestCase):
    def setUp(self):
        self.events = Queue()
        self.vision = Vision(
            parse_options(["--offline", "--studio"]),
            None,
            Mock(),
            lambda key, job: self.events.put((key, job)),
        )
        self.addCleanup(self.vision.close)
        self.vision.options["frusta"] = False
        self.frame = SimpleNamespace(
            matrix=np.eye(3),
            timestamp_ns=123,
            depth=np.ones((12, 12)),
            rgb=np.zeros((12, 12, 3), dtype=np.uint8),
        )
        self.view = View(self.frame, np.eye(4))
        self.pose = {"pose": SimpleNamespace(q=(), claws=(60, 60))}

    def test_sampling_and_pick(self):
        vision = self.vision
        vision.status = "record"
        vision.views = {"head": self.view}
        self.frame.depth[0, 0] = np.nan
        for step, n in [(9, 3), (5, 8), (3, 15), (2, 35), (1, 143)]:
            vision.action("stride", step)
            self.assertEqual(vision.n, n)
            vision.action("pick", [0, "head", 0.51, 0.51])
            np.testing.assert_allclose(vision.point, [6, 6, 1])
        for step in [0, True, 1.5, -1]:
            with self.assertRaises(ValueError):
                vision.action("stride", step)

    def test_video_advances_and_freeze_rejects_older_cloud(self):
        vision = self.vision
        vision.status = "loading"
        gate = Event()
        self.addCleanup(gate.set)
        old = Mock()
        old.transform = np.eye(4)
        old.points.side_effect = lambda stride: gate.wait(3) and self.view.points(stride)
        vision.simulation_frame(self.pose, {"head": old}, {"head": "a"})
        first = vision._job
        vision.simulation_frame(self.pose, {"head": self.view}, {"head": "b"})
        self.assertIs(first, vision._job)
        self.assertEqual(vision.packet["images"]["head"], "b")
        vision.action("freeze", None)
        vision.action("stride", 1)
        gate.set()
        key, job = self.events.get(timeout=3)
        self.assertEqual(key, "_cloud")
        vision.finish_cloud(job)
        self.assertEqual(vision.n, 144)

    def test_close_discards_pending_cloud(self):
        vision = self.vision
        vision.status = "loading"
        vision.simulation_frame(self.pose, {"head": self.view}, {})
        _, job = self.events.get(timeout=3)
        vision.close()
        vision.finish_cloud(job)
        self.assertFalse(vision.clouds)
        self.assertEqual(vision.n, 0)

    def test_live_density_replaces_cloud(self):
        vision = self.vision
        vision.status = "loading"
        vision.simulation_frame(self.pose, {"head": self.view}, {})
        vision.finish_cloud(self.events.get(timeout=3)[1])
        self.assertEqual(vision.n, 36)
        vision.action("stride", 1)
        vision.finish_cloud(self.events.get(timeout=3)[1])
        self.assertEqual(vision.n, 144)
        vision.action("cloud", None)
        self.assertEqual(vision.n, 0)

    def test_projection_matches_pixel_for_nonuniform_depth(self):
        self.frame.matrix = np.array([[420, 0, 6], [0, 410, 5], [0, 0, 1]], dtype=float)
        self.view.transform[:3, :3] = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
        self.view.transform[:3, 3] = [0.2, 0.35, -0.4]
        self.frame.depth = np.linspace(0.1, 2, 144).reshape(12, 12)
        for step in (5, 3, 2, 1):
            points, _ = self.view.points(step)
            expected = [
                self.view.pick((u + 0.5) / 12, (v + 0.5) / 12)
                for v in range(0, 12, step)
                for u in range(0, 12, step)
            ]
            np.testing.assert_allclose(points, expected, atol=5e-7)
