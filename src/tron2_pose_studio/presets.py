"""Validated poses and atomic, per-device preset storage."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .prepare import PREPARE_PATHS


@dataclass(frozen=True)
class Pose:
    q: tuple[float, ...]  # SDK radians, left 7 + right 7 + head pitch/yaw.
    claws: tuple[float, ...] | None  # OEM percent, left then right.

    @classmethod
    def read(cls, q, claws) -> Pose:
        joints = np.asarray(q, dtype=float)
        openings = None if claws is None else np.asarray(claws, dtype=float)
        if joints.shape != (16,) or not np.isfinite(joints).all():
            raise ValueError("需要 16 个有限的关节角（rad）。")
        if openings is not None and (
            openings.shape != (2,)
            or not np.isfinite(openings).all()
            or np.any(openings < 0)
            or np.any(openings > 100)
        ):
            raise ValueError("需要两个 0–100% 夹爪开度。")
        return cls(tuple(joints), None if openings is None else tuple(openings))

    def document(self) -> dict:
        return {"q_rad": list(self.q), "gripper_percent": list(self.claws)}


def read_presets(path: Path, robot_id: str) -> dict[str, tuple[Pose, ...]]:
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    if doc["version"] != 1 or doc["robot_accid"] != robot_id:
        raise ValueError(f"预设版本或机器人编号不匹配：{path}")
    presets = {}
    for name, steps in doc["presets"].items():
        if not steps or name in PREPARE_PATHS:
            raise ValueError(f"无效预设：{name}")
        poses = tuple(Pose.read(step["q_rad"], step["gripper_percent"]) for step in steps)
        if any(pose.claws is None for pose in poses):
            raise ValueError(f"预设缺少夹爪开度：{name}")
        presets[name] = poses
    return presets


def write_presets(path: Path, robot_id: str, presets: dict[str, tuple[Pose, ...]]) -> None:
    doc = {
        "version": 1,
        "robot_accid": robot_id,
        "presets": {name: [pose.document() for pose in poses] for name, poses in presets.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(doc, temp, indent=2, ensure_ascii=False)
            temp.write("\n")
            temp.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
