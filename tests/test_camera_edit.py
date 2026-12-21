"""RGB-D workspace tests without robot, simulator, or object metadata."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from tron2_pose_studio.station.camera_edit import EditHistory, edit, select_surface
from tron2_pose_studio.station.target import Target
from tron2_pose_studio.station.vision import View


def image(depth, x=0.0):
    frame = SimpleNamespace(depth=depth, matrix=np.array([[10., 0, 5], [0, 10., 5], [0, 0, 1]]),
                            shape=(11, 11))
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [x, 0., 1.]
    return View(frame, transform)


class CameraEdits(unittest.TestCase):
    def setUp(self):
        self.data = np.full((11, 11), .6)
        self.frames = SimpleNamespace(
            depth_frames=[(1, {"head": image(self.data)}), (2, {"head": image(self.data, 1.)})],
            inspect=False,
        )
        self.t = Target(-.48)
        self.s = SimpleNamespace(
            side="left", target=self.t, vision=self.frames, edits={"left": EditHistory()},
            teach=False, program=SimpleNamespace(preview=False), dragging=False, invalidate=Mock(),
        )

    def run_edit(self, key, args):
        edit(self.s, [key, "left", args])

    def test_capture_time_extrinsics(self):
        orientation = self.t.tool.as_matrix()
        self.run_edit("surface", ["head", 1, .5, .5])
        np.testing.assert_allclose(self.t.grasp, [0, 0, .4], atol=1e-9)
        np.testing.assert_allclose(self.t.tool.as_matrix(), orientation)
        self.run_edit("surface", ["head", 2, .5, .5])
        np.testing.assert_allclose(self.t.grasp, [1, 0, .4], atol=1e-9)
        self.run_edit("surface", ["head", 0, .5, .5])
        self.assertEqual(self.s.notice, "noSurface")
        self.assertEqual(self.s.invalidate.call_count, 2)

    def test_nearby_or_plane(self):
        self.data[5, 5] = 0
        p, kind = select_surface(self.frames, "head", 1, .5, .5, .15)
        self.assertEqual(kind, "near")
        self.assertAlmostEqual(p[2], .4)
        self.data[:, :5] = .25
        p, kind = select_surface(self.frames, "head", 1, .5, .5, .15)
        self.assertEqual(kind, "plane")
        self.assertAlmostEqual(p[2], .15)

    def test_no_depth(self):
        self.frames.depth_frames = [(3, {"head": image(None)})]
        p, kind = select_surface(self.frames, "head", 3, .5, .5, .2)
        self.assertEqual(kind, "plane")
        self.assertAlmostEqual(p[2], .2)

    def test_fixed_height_and_history(self):
        start = self.t.grasp.copy()
        self.run_edit("plane", [.35, .22])
        np.testing.assert_allclose(self.t.grasp, [.35, .22, start[2]])
        self.run_edit("translate", ["z", .005])
        self.run_edit("translate", ["z", .001])
        self.assertAlmostEqual(self.t.grasp[2], start[2] + .006)
        self.run_edit("history", "undo")
        self.assertAlmostEqual(self.t.grasp[2], start[2])
        self.run_edit("history", "redo")
        self.assertAlmostEqual(self.t.grasp[2], start[2] + .006)

    def test_both_pivots(self):
        for pivot, angle in [("tcp", 1.), ("grasp", .5)]:
            self.t.pivot = pivot
            fixed = self.t.point.copy()
            self.run_edit("ring", Rotation.from_euler("y", angle).as_quat())
            np.testing.assert_allclose(self.t.point, fixed)
            old = self.t.grasp.copy()
            self.run_edit("translate", ["tool", .005])
            np.testing.assert_allclose(self.t.grasp-old, self.t.tool.apply([.005, 0., 0.]))

    def test_restore_class_defaults(self):
        from copy import deepcopy
        history = self.s.edits["left"]
        history.record((deepcopy(self.t), None), None)
        self.t.retip(30)
        self.t.pivot = "tcp"
        self.t.reference("tool")
        self.run_edit("history", "undo")
        self.assertEqual((self.t.offset, self.t.pivot, self.t.frame), (42, "grasp", "table"))
