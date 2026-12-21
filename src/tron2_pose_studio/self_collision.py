"""Screen native MoveJ joint interpolation against the OEM TRON2 body geometry."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from .gripper import allow_closed_pads, drive_from_opening

_SAMPLE_STEP_RAD = 0.02
# Match the existing TRON2 mesh checks and ignore numerical contact noise.
_PENETRATION_TOLERANCE_M = 0.0001
# The gripper linkage follows the drive with the signed multipliers below.
_CLAW_JOINTS = (
    ("drive", 1),
    ("crank_right", 1),
    ("bar_left", 1),
    ("bar_right", 1),
    ("tip_left", -1),
    ("tip_right", -1),
)


class Tron2SelfCollision(RuntimeError):
    """Report the colliding OEM links at a sampled joint configuration."""

    def __init__(self, links: tuple[str, str], fraction: float, penetration_m: float):
        self.links = links
        self.fraction = fraction
        self.penetration_m = penetration_m
        phase = {0.0: "measured start", 1.0: "target"}.get(
            fraction,
            f"{fraction:.1%} of joint interpolation",
        )
        super().__init__(
            f"self-collision: {links[0]} hits {links[1]} at {phase} "
            f"({1000.0 * penetration_m:.2f} mm model overlap)"
        )

    def details(self) -> dict:
        return {"links": list(self.links), "fraction": self.fraction, "penetration_m": self.penetration_m}


class Tron2MoveJCollisionCheck:
    """Use the OEM contact rules with measured arm, head and claw positions."""

    def __init__(self, joint_names: tuple[str, ...], model_path: Path):
        try:
            spec = mujoco.MjSpec.from_file(str(model_path))
            spec.meshdir = str(Path(model_path).resolve().parent.parent / "meshes")
            allow_closed_pads(spec)
            model = spec.compile()
        except ValueError as error:
            raise RuntimeError(
                f"Cannot load the OEM TRON2 collision model at {model_path}. "
                f"Verify the pinned model directory. {error}"
            ) from error
        self._model = model
        self._sdk_qpos = [int(model.joint(name).qposadr[0]) for name in joint_names]
        self._claw_qpos = [
            [int(model.joint(f"grasper_{side}_{joint}_Joint").qposadr[0]) for joint, _ in _CLAW_JOINTS]
            for side in ("L", "R")
        ]
        self._claw_signs = np.array([sign for _, sign in _CLAW_JOINTS])
        base = model.body("base_Link").id
        shoulders = {model.body(f"proximal_pitch_{side}_Link").id for side in ("L", "R")}
        on_robot = np.zeros(model.nbody, dtype=bool)
        on_arm = np.zeros_like(on_robot)
        for body in range(1, model.nbody):
            parent = model.body_parentid[body]
            on_robot[body] = body == base or on_robot[parent]
            on_arm[body] = body in shoulders or on_arm[parent]
        self._robot_geoms = on_robot[model.geom_bodyid]
        self._arm_geoms = on_arm[model.geom_bodyid]

    def check(self, measured: np.ndarray, goal: np.ndarray, openings: tuple[float, float]) -> None:
        """Check both endpoints and samples spaced by at most 0.02 rad per axis."""
        data = mujoco.MjData(self._model)
        for positions, opening in zip(self._claw_qpos, openings, strict=True):
            data.qpos[positions] = self._claw_signs * drive_from_opening(opening)
        target = measured.copy()
        target[:14] = goal
        delta = target - measured
        self._check_pose(data, measured, 0.0)
        segments = math.ceil(float(np.max(np.abs(delta))) / _SAMPLE_STEP_RAD)
        if segments == 0:
            return
        self._check_pose(data, target, 1.0)
        for sample in range(1, segments):
            fraction = sample / segments
            self._check_pose(data, measured + fraction * delta, fraction)

    def _check_pose(self, data: mujoco.MjData, q16: np.ndarray, fraction: float) -> None:
        model = self._model
        data.qpos[self._sdk_qpos] = q16
        mujoco.mj_fwdPosition(model, data)
        contact = min(
            (
                contact
                for contact in data.contact
                if contact.dist < -_PENETRATION_TOLERANCE_M
                and self._robot_geoms[contact.geom1]
                and self._robot_geoms[contact.geom2]
                and (self._arm_geoms[contact.geom1] or self._arm_geoms[contact.geom2])
            ),
            key=lambda contact: contact.dist,
            default=None,
        )
        if contact is None:
            return
        first = model.body(model.geom_bodyid[contact.geom1]).name
        second = model.body(model.geom_bodyid[contact.geom2]).name
        if not self._arm_geoms[contact.geom1]:
            first, second = second, first
        raise Tron2SelfCollision((first, second), fraction, -float(contact.dist))
