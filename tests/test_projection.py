import importlib.util
import unittest
from io import BytesIO
from threading import Lock
from types import SimpleNamespace

import numpy as np
import yourdfpy

from tron2_pose_studio.calibration import Tron2Calibration


class CameraTest(unittest.TestCase):
    def setUp(self):
        c = self.cal = Tron2Calibration.__new__(Tron2Calibration)
        c.base_link = "base"
        c._fk_lock = Lock()
        c._model = yourdfpy.URDF.load(
            BytesIO(b"""<robot name="test"><link name="base"/><link name="wrist"/>
          <joint type="revolute" name="pivot"><parent link="base"/><child link="wrist"/>
          <origin xyz="0.0338 0 1.2125"/><axis xyz="0 0 1"/>
          <limit lower="-3" upper="3" effort="1" velocity="1"/></joint></robot>""")
        )
        c.cameras = {
            "head": SimpleNamespace(
                parent_link="base",
                ros_to_urdf=(),
                joint_compensation=None,
                mount_cv=np.eye(4),
                size=(200, 100),
                matrix=np.array([[100.0, 0, 100], [0, 100, 50], [0, 0, 1]]),
                distortion=None,
            )
        }
        for side in ("left", "right"):
            c.cameras[side + "_wrist"] = SimpleNamespace(
                parent_link="wrist",
                ros_to_urdf=((side, "pivot"),),
                joint_compensation=None,
                mount_cv=np.eye(4),
            )

    def test_named_fk_resets_unspecified_axes(self):
        t = self.cal.pose_cv("left_wrist", {"left": np.pi / 2})
        np.testing.assert_allclose(t[:3, 0], [0, 1, 0], atol=1e-8)
        np.testing.assert_allclose(self.cal.pose_link("wrist", {})[:3, :3], np.eye(3))

    def test_invalid_sample_rejected(self):
        for joints in ({}, {"left": float("nan")}):
            with self.assertRaises(ValueError):
                self.cal.pose_cv("left_wrist", joints)
        with self.assertRaises(ValueError):
            self.cal.pose_link("wrist", {"other": 1.0})

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "install the camera extra")
    def test_pixel_projection_and_visibility(self):
        from tron2_pose_studio.projection import _project, head_projection

        rgb = np.zeros((100, 200, 3), np.uint8)
        result, _ = head_projection(self.cal, rgb, {"left": 0.0, "right": 0.0})
        np.testing.assert_equal(result[50, 100], [51, 250, 192])
        self.assertFalse(rgb.any())
        for xyz in ([0, 0, -1], [10, 0, 1]):
            self.assertFalse(
                _project(np.array(xyz), np.eye(4), self.cal.cameras["head"].matrix, 200, 100)["visible"]
            )
        with self.assertRaises(ValueError):
            head_projection(self.cal, rgb[:-1], {})
