"""Project measured SDK TCPs onto a synchronized and rectified head image."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from .calibration import Tron2Calibration

_WRIST_TO_SDK_TCP_M = np.array([-0.0338, 0.0, -0.2125])
_SHADOW = (20, 24, 28)


def _tool_points(calibration: Tron2Calibration, joints: Mapping[str, float]) -> dict[str, np.ndarray]:
    points = {}
    for side in ("left", "right"):
        spec = calibration.cameras[f"{side}_wrist"]
        try:
            model_joints = {urdf_name: joints[ros_name] for ros_name, urdf_name in spec.ros_to_urdf}
        except KeyError as error:
            raise ValueError(f"{side} tool pose needs measured joint {error.args[0]}") from error
        wrist = calibration.pose_link(spec.parent_link, model_joints)
        rotation = wrist[:3, :3]
        sdk_tcp = wrist[:3, 3] + rotation @ _WRIST_TO_SDK_TCP_M
        points[f"{side}.tcp_0"] = sdk_tcp
    return points


def _project(
    world: np.ndarray,
    pose_cv: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
) -> dict:
    # Project in the OpenCV
    # axes directly because the captured RGB is already rectified.
    x, y, z = pose_cv[:3, :3].T @ (world - pose_cv[:3, 3])
    pixel = None
    visible = False
    if z > 1e-6:
        u = float(k[0, 0] * x / z + k[0, 2])
        v = float(k[1, 1] * y / z + k[1, 2])
        pixel = [u, v]
        visible = -0.5 <= u <= width - 0.5 and -0.5 <= v <= height - 0.5
    return {"base_m": world.tolist(), "pixel_uv": pixel, "camera_z_m": float(z), "visible": visible}


def _pixel(image: np.ndarray, point: dict) -> tuple[int, int] | None:
    if not point["visible"]:
        return None
    height, width = image.shape[:2]
    u, v = (round(value) for value in point["pixel_uv"])
    return min(max(u, 0), width - 1), min(max(v, 0), height - 1)


def _text(
    image: np.ndarray,
    label: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.43,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = image.shape[:2]
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    x, y = position
    origin = (
        min(max(x, 2), max(2, width - text_width - 2)),
        min(
            max(y, text_height + 2),
            max(text_height + 2, height - baseline - 2),
        ),
    )
    cv2.putText(image, label, origin, font, scale, _SHADOW, 3, cv2.LINE_AA)
    cv2.putText(image, label, origin, font, scale, color, 1, cv2.LINE_AA)


def _marker(
    image: np.ndarray,
    pixel: tuple[int, int],
    color: tuple[int, int, int],
    label: str,
    text_position: tuple[int, int],
) -> None:
    x, y = text_position
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
    x = min(max(x, 2), max(2, image.shape[1] - text_width - 2))
    leader = (x + text_width + 2 if x < pixel[0] else x - 2), y - 4
    cv2.line(image, pixel, leader, _SHADOW, 3, cv2.LINE_AA)
    cv2.line(image, pixel, leader, color, 1, cv2.LINE_AA)
    cv2.circle(image, pixel, 4, _SHADOW, 2, cv2.LINE_AA)
    cv2.circle(image, pixel, 3, color, -1, cv2.LINE_AA)
    _text(image, label, (x, y), color)


def _distortion(coefficients) -> np.ndarray | None:
    if coefficients is None:
        return None
    values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if not values.size:
        return None
    if values.size not in (4, 5, 8, 12, 14) or not np.isfinite(values).all():
        raise ValueError("Expected finite OpenCV pinhole distortion coefficients")
    return values


def _rectify_rgb(rgb: np.ndarray, matrix: np.ndarray, distortion) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H×W×3 uint8 RGB image")
    dist = _distortion(distortion)
    if dist is None or not dist.any():
        return rgb
    return cv2.undistort(rgb, matrix, dist, newCameraMatrix=matrix)


def head_projection(calibration, rgb, joints):
    """Project the actual TCPs from the joint sample paired with this exposure."""
    camera = calibration.cameras["head"]
    height, width = rgb.shape[:2]
    if camera.size != (width, height):
        raise ValueError("图像分辨率与标定不符")
    frame = _rectify_rgb(rgb.copy(), camera.matrix, camera.distortion)
    transform = calibration.pose_cv("head", joints)
    points = _tool_points(calibration, joints)
    visible = []
    for side in ("left", "right"):
        xyz = points[f"{side}.tcp_0"]
        pixel = _pixel(frame, _project(xyz, transform, camera.matrix, width, height))
        if pixel is not None:
            x, y = pixel
            _marker(
                frame,
                pixel,
                (51, 250, 192),
                f"{side[0].upper()} TCP",
                (x - 65 if side == "left" else x + 12, y - 18),
            )
            visible.append("左" if side == "left" else "右")
    status = "、".join(visible) + "臂 TCP · 同帧关节投影" if visible else "双臂 TCP 均在画面外"
    return frame, status
