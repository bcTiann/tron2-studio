"""Two named arms, one DACH_TRON2A articulation."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from env.global_configs import ROBOTS_PATH
from env.robot_manager.robot_config.tron2_gripper import GRIPPER_SCALE, joint_names

AXES = ("proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
ASSET = Path(ROBOTS_PATH) / "tron2"


def camera(name, c):
    # The optical transform already includes the optical centre offset.
    mount = np.asarray(c["T_parent_camera_cv"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
    return dict(
        name=f"cam_{name}",
        link=c["parent_link"],
        mesh="pinhole",
        type="D455" if name == "head" else "D405",
        pos=mount[:3, 3].tolist(),
        ori=np.roll(Rotation.from_matrix(mount[:3, :3]).as_quat(), 1).tolist(),
        calibration=dict(
            resolution=c["image_size"],
            camera_matrix=c["camera_matrix"],
            distortion=c["distortion"],
            clipping_range=[0.08 if name == "head" else 0.03, 10.0],
        ),
    )


class Tron2Arm:
    robot_name = "tron2"
    robot_type = "arm"
    is_coupled = True
    preserve_gripper_order = True
    base_link = "base_Link"
    ee_type = "gripper"
    gripper_scale = GRIPPER_SCALE
    delta_matrix = inv_delta_matrix = np.eye(3)
    urdf_path = str(ASSET / "tron2a/DACH_TRON2A/urdf/robot_grasper.urdf")

    def __init__(self, cfg):
        side = self.side
        self.default_root_pos = cfg["default_root_pos"]
        self.default_root_rot = cfg["default_root_rot"]
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.arm_joints_name = [f"{axis}_{side}_Joint" for axis in AXES]
        self.ee_joint_name = self.arm_joints_name[-1]
        self.ee_link_name = f"grasper_base_{side}_Link"
        # The right crank follows the left crank 1:1 in USD. It has zero drive gains.
        drive, crank = joint_names(side)
        self.gripper_joints_name = [drive, crank]
        self.gripper_move = dict(base=drive, sign=1, mimic=[crank, 1.0, 0.0])
        self.gripper_finger_links = tuple(f"grasper_{side}_jaw_{f}_Link" for f in ("left", "right"))

    @staticmethod
    def body_cameras():
        """All mounts belong to the shared articulation, independent of arm order."""
        virtual = os.environ.get("TRON2_GUI_SIM_CAMERAS")
        rig = json.loads(virtual) if virtual else json.loads((ASSET / "calibration.json").read_text())["cameras"]
        return [camera(name, rig[name]) for name in ("head", "left_wrist", "right_wrist")]


class Tron2Left(Tron2Arm):
    side = "L"


class Tron2Right(Tron2Arm):
    side = "R"
