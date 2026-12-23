"""Nominal pinhole rig for the public DACH_TRON2A model, never physical calibration."""

import json
from threading import Lock

import numpy as np
from yourdfpy import URDF

from .calibration import CalibratedCamera, CameraKinematics


class SimulationRig(CameraKinematics):
    # Share FK with measured cameras, but expose no hardware/ROS pose API.
    base_link = "base_Link"

    def __init__(self, vendor):
        self._model = URDF.load(str(vendor), load_meshes=False, build_collision_scene_graph=False)
        self._fk_lock = Lock()
        self.provenance = {"urdf": {"path": str(vendor)}, "source": "virtual"}
        self.cameras = virtual_cameras()

    def payload(self):
        return encode(self.cameras)


def virtual_cameras():
    cameras = {}

    def add(name, link, position, rotation, focal):
        # OpenCV axes: columns are right, down, forward in parent coordinates.
        mount = np.eye(4)
        mount[:3, :3] = rotation
        mount[:3, 3] = position
        matrix = np.array([[focal, 0, 320.0], [0, focal, 240.0], [0, 0, 1.]])
        cameras[name] = CalibratedCamera(
            matrix, np.zeros(5), (640, 480), link, name, name, mount, (), None
        )

    # Just outside the public head mesh, centred on the base sagittal plane.
    add("head", "head_pitch_Link", [0.078, -0.03009, 0.018],
        [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], 370)
    # Match the planner's nominal wrist case centre and 15 degree bracket.
    a = np.deg2rad(15)
    c, s = np.cos(a), np.sin(a)
    rotation = np.array([[0, -c, -s], [-1, 0, 0], [0, s, -c]])
    position = np.array([0.073195, 0, -0.089676]) - rotation @ [0.009, 0, -0.0078]
    for name, side in (("left_wrist", "L"), ("right_wrist", "R")):
        add(name, f"wrist_roll_{side}_Link", position, rotation, 330)
    return cameras


def encode(cameras):
    """Only camera geometry is passed to RoboDojo."""
    return json.dumps({
        name: dict(parent_link=cam.parent_link, image_size=cam.size,
                   camera_matrix=cam.matrix.tolist(), distortion=cam.distortion.tolist(),
                   T_parent_camera_cv=cam.mount_cv.tolist())
        for name, cam in cameras.items()
    }, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    print(encode(virtual_cameras()))
