"""Exercise the public model, SSH launch payload and actual RoboDojo camera adapter on CPU."""

import json
import os
import runpy
import shlex
import subprocess
import sys
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.client import PROTOCOL_JOINT_NAMES
from tron2_pose_studio.station.isaac import Lens, launch

SIM = "--studio --studio-sources --isaac-host sim --isaac-root /lab".split()


@skipUnless(find_spec("cv2"), "camera extra")
class VirtualTests(TestCase):
    def test_no_virtual_hardware_or_partial_calibration(self):
        for extra in (["--offline", "--bundle", "missing"], ["--offline", "--calibration-root", "."],
                      ["--enable-motion", "--robot-host", "robot", "--robot-id", "DACH_TRON2A_EXAMPLE"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_options(SIM + extra)
        args = parse_options(SIM + ["--offline", "--bundle", "missing", "--calibration-root", ".",
                                    "--robot-id", "DACH_TRON2A_EXAMPLE"])
        self.assertTrue(args.bundle)
        self.assertIn("virtual_rig=''", shlex.split(launch("sim", "/lab")[0][-1])[2])

    @skipUnless(assets.CACHE.is_dir(), "public robot model not installed")
    def test_projection_and_overlay(self):
        args = parse_options(SIM + ["--offline"])
        rig, _, _ = models(args)
        self.assertFalse(args.robot_host or args.camera_host or args.enable_motion or args.bundle)
        q = dict.fromkeys(PROTOCOL_JOINT_NAMES, 0.)
        q["head_pitch_Joint"] = 0.96
        transforms = rig.camera_poses(q)
        for name, cam in rig.cameras.items():
            pose = transforms[name] if name == "head" else cam.mount_cv
            # Table centre and both open finger tips in their wrist frames.
            targets = [[.64, .07, -.48]] if name == "head" else [
                [-.0338, y, -.2545] for y in (-.045, .045)
            ]
            lens = Lens(cam)
            for point in targets:
                xyz = pose[:3, :3].T @ (point - pose[:3, 3])
                self.assertGreater(xyz[2], .08)
                u, v, _ = cam.matrix @ xyz / xyz[2]
                self.assertTrue(0 < u < 640 and 0 < v < 480, (name, u, v))
                np.testing.assert_allclose(lens.rays[int(v), int(u)] * xyz[2], xyz, atol=.002)
        q["wrist_roll_L_Joint"] = .5
        moved = rig.camera_poses(q)
        self.assertFalse(np.allclose(moved["left_wrist"], transforms["left_wrist"]))
        np.testing.assert_allclose(moved["right_wrist"], transforms["right_wrist"])

        script = shlex.split(launch("sim", "/lab", rig=rig)[0][-1])[2]
        subprocess.run(["bash", "-n", "-c", script], check=True)
        assignment = next(line for line in script.splitlines() if line.startswith("virtual_rig="))
        payload = shlex.split(assignment)[0].split("=", 1)[1]
        self.assertEqual(set(json.loads(payload)), set(rig.cameras))
        root = Path(__file__).resolve().parents[1] / "integrations/robodojo/overlay"
        with patch.dict(os.environ, TRON2_GUI_SIM_CAMERAS=payload), patch.dict(
            sys.modules, {"env.global_configs": SimpleNamespace(ROBOTS_PATH="/nonexistent")}
        ), patch.object(sys, "path", [str(root), *sys.path]):
            adapter = runpy.run_path(str(root / "env/robot_manager/robot_class/tron2.py"))
            views = adapter["Tron2Arm"].body_cameras()
        self.assertEqual(len(views), 3)
        for view in views:
            cam = rig.cameras[view["name"][4:]]
            self.assertEqual(view["link"], cam.parent_link)
            np.testing.assert_allclose(view["calibration"]["camera_matrix"], cam.matrix)
            np.testing.assert_allclose(view["pos"], cam.mount_cv[:3, 3])
            rot = Rotation.from_quat(np.roll(view["ori"], -1)).as_matrix()
            np.testing.assert_allclose(rot @ np.diag([1, -1, -1]), cam.mount_cv[:3, :3], atol=1e-12)
