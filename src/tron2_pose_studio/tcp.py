"""Conversions between controller TCPs and approach-axis tool frames."""

import re
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

GRASP_OFFSETS_MM = (30, 42)
REFERENCE = {"SDK TCP": 0, **{f"工具前移 {mm} mm (PYR)": mm for mm in sorted(GRASP_OFFSETS_MM, reverse=True)}}
# Tool +X points along SDK −Z. The lateral axis stays fixed.
SDK_FROM_TOOL = Rotation.from_matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])


def reference_pose(xyz, wxyz, offset_mm):
    """Map an SDK pose to the selected point and axes, both in base_Link."""
    rotation = Rotation.from_quat(wxyz, scalar_first=True)
    point = np.asarray(xyz) - rotation.apply([0, 0, offset_mm / 1000])
    return point, rotation * SDK_FROM_TOOL if offset_mm else rotation


def parse_vector(text, size):
    parts = re.split(r"[,，\s]+", text.strip().strip("[]()").strip())
    if len(parts) != size:
        raise ValueError(f"需要 {size} 个数，用空格或逗号分隔。")
    try:
        values = np.asarray(parts, dtype=float)
    except ValueError:
        raise ValueError("请输入数字，用空格或逗号分隔。") from None
    if not np.isfinite(values).all():
        raise ValueError("位姿必须是有限数值。")
    return values


def sdk_pose(point, rotation, offset_mm):
    if offset_mm:
        rotation = rotation * SDK_FROM_TOOL.inv()
    return point + rotation.apply([0, 0, offset_mm / 1000]), rotation.as_quat(scalar_first=True)


def parse_target(position, orientation, offset_mm):
    point = parse_vector(position, 3)
    if offset_mm:
        pitch, yaw, roll = parse_vector(orientation, 3)
        rotation = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
    else:
        quat = parse_vector(orientation, 4)
        if not np.isclose(np.linalg.norm(quat), 1, atol=0.005):
            raise ValueError("W X Y Z 需要单位四元数。")
        rotation = Rotation.from_quat(quat, scalar_first=True)
    return sdk_pose(point, rotation, offset_mm)


def vector_text(values, digits=6):
    return ", ".join(
        f"{v:.{digits}f}".rstrip("0").rstrip(".") if round(float(v), digits) else "0" for v in values
    )


def orientation_text(rotation, offset_mm):
    if not offset_mm:
        return vector_text(rotation.as_quat(scalar_first=True), 5)
    with warnings.catch_warnings():
        # At pitch ±90°, SciPy combines yaw and roll and fixes roll at zero.
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        yaw, pitch, roll = rotation.as_euler("ZYX", degrees=True)
    return vector_text([pitch, yaw, roll], 4)
