"""MuJoCo/Mink endpoint inverse kinematics for OEM TRON2 SDK TCP poses."""

from __future__ import annotations

import math
from copy import copy
from functools import cached_property
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import Tron2Calibration
from .mink_model import build_mink_model
from .self_collision import Tron2MoveJCollisionCheck

_ARM_JOINTS = (
    "proximal_pitch",
    "proximal_roll",
    "proximal_yaw",
    "elbow",
    "wrist_yaw",
    "wrist_pitch",
    "wrist_roll",
)
_ARM_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}
# DACH_TRON2A robot_zeromass_graser.urdf: L_ee_Joint and R_ee_Joint share this fixed TCP mount.
_WRIST_TO_SDK_TCP_M = np.array([-0.0338, 0.0, -0.2125])
# DACH_TRON2A controller command bounds in SDK joint order (radians).
_OEM_BOUNDS_RAD = {
    "left": (
        [-3.14159, -0.261799, -3.66519, -2.61799, -1.74533, -0.7505, -0.7505],
        [2.60054, 2.96706, 1.48353, 0.523599, 1.39626, 0.7505, 0.7505],
    ),
    "right": (
        [-3.14159, -2.96706, -1.48353, -2.61799, -1.39626, -0.7505, -0.7505],
        [2.60054, 0.261799, 3.66519, 0.523599, 1.74533, 0.7505, 0.7505],
    ),
}
# Prefer a precise fit. If restarts still leave a small residual, report and use
# that endpoint within the fallback budget (metres and degrees).
_PREFERRED_POSITION_M = 0.0005
_PREFERRED_ROTATION_DEG = 0.2
_MAX_POSITION_RESIDUAL_M = 0.002
_MAX_ROTATION_RESIDUAL_DEG = 1.0
_POSTURE_COST = 0.001
_QP_DAMPING = 1e-7
_MAX_ITERATIONS = 60
# Solve for a joint displacement. This unit timestep is unrelated to SDK motion timing.
_IK_DT = 1.0


class IKUnreachable(RuntimeError):
    """No solver seed yielded a sufficiently accurate endpoint."""

    def __init__(self, side: str, position_error_m: float, rotation_error_deg: float):
        self.position_error_m = position_error_m
        self.rotation_error_deg = rotation_error_deg
        super().__init__(
            f"{side} endpoint IK residual is {1000 * position_error_m:.2f} mm and {rotation_error_deg:.2f} deg"
        )


def _vector(values, size: int, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} requires {size} finite values")
    return vector


def _wrist_elbow_seeds(seed: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Sample alternate wrist postures and elbow branches inside the OEM limits."""
    midpoint = (lower + upper) / 2.0
    quarter_span = (upper - lower) / 4.0
    for joint in (4, 5, 6):
        for direction in (-1.0, 1.0):
            initial = seed.copy()
            initial[joint] = midpoint[joint] + direction * quarter_span[joint]
            yield initial
    for elbow in (-1.0, 1.0):
        for wrist in (-1.0, 1.0):
            initial = seed.copy()
            # Pair both elbow bends with two different wrist yaw/pitch/roll configurations.
            directions = np.array([elbow, wrist, elbow * wrist, -wrist])
            initial[3:] = midpoint[3:] + directions * quarter_span[3:]
            yield initial


def _precise(errors: tuple[float, float]) -> bool:
    return errors[0] <= _PREFERRED_POSITION_M and errors[1] <= _PREFERRED_ROTATION_DEG


def _excess(errors: tuple[float, float]) -> float:
    return max(errors[0] / _MAX_POSITION_RESIDUAL_M, errors[1] / _MAX_ROTATION_RESIDUAL_DEG)


def _starts(seed: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Retry the measured branch first, then use different shoulder, elbow and wrist branches."""
    yield (seed + (lower + upper) / 2.0) / 2.0
    for index in (2, 3):
        for direction in (-1.0, 1.0):
            initial = seed.copy()
            initial[index] += direction * 0.6
            yield np.clip(initial, lower, upper)
    yield from _wrist_elbow_seeds(seed, lower, upper)


class Tron2EndpointIK:
    """Solve one SDK TCP pose, preserving the other arm and head encoder angles."""

    def __init__(self, calibration: Tron2Calibration, collision_xml: Path | None = None):
        self.collision_xml = collision_xml
        self.calibration = calibration
        self._names = {
            side: tuple(f"{joint}_{side[0].upper()}_Joint" for joint in _ARM_JOINTS) for side in _ARM_SLICES
        }
        self._bounds = {side: np.asarray(bounds) for side, bounds in _OEM_BOUNDS_RAD.items()}
        names = (*self._names["left"], *self._names["right"], "head_pitch_Joint", "head_yaw_Joint")
        arm_bounds = {
            joint: bounds
            for side in _ARM_SLICES
            for joint, bounds in zip(self._names[side], self._bounds[side].T, strict=True)
        }
        self._joint_names = names
        self._model = build_mink_model(calibration, names, arm_bounds, _WRIST_TO_SDK_TCP_M)
        self._qpos_addresses = np.array([self._model.joint(name).qposadr[0] for name in names])
        dof_addresses = np.array([self._model.joint(name).dofadr[0] for name in names])
        joint_ids = np.array([self._model.joint(name).id for name in names])

        self._sites = {side: self._model.site(f"sdk_tcp_{side}").id for side in _ARM_SLICES}
        self._freeze = {}
        self._limit = {}
        for side, arm in _ARM_SLICES.items():
            held = np.ones(len(names), dtype=bool)
            held[arm] = False
            self._freeze[side] = mink.DofFreezingTask(self._model, dof_addresses[held].tolist())
            # Firmware readback on a held axis can be just outside its command
            # bounds. Apply inequalities to the commanded arm and retain the
            # measured values of all frozen axes, even in that case.
            limit_model = copy(self._model)
            limit_model.jnt_limited[joint_ids[held]] = 0
            self._limit[side] = mink.ConfigurationLimit(limit_model, gain=1.0)

    def _configuration(self, measured: np.ndarray) -> np.ndarray:
        qpos = self._model.qpos0.copy()
        qpos[self._qpos_addresses] = measured
        return qpos

    @staticmethod
    def _site_wxyz(data, site: int) -> np.ndarray:
        wxyz = np.empty(4)
        mujoco.mju_mat2Quat(wxyz, data.site_xmat[site])
        return wxyz

    def pose(self, side: str, joint_q_rad) -> tuple[np.ndarray, np.ndarray]:
        """Return base_Link XYZ metres and WXYZ quaternion for exactly one arm."""
        if side not in _ARM_SLICES:
            raise ValueError("side must be left or right")
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        data = mujoco.MjData(self._model)
        data.qpos[:] = self._configuration(measured)
        mujoco.mj_kinematics(self._model, data)
        site = self._sites[side]
        return data.site_xpos[site].copy(), self._site_wxyz(data, site)

    @cached_property
    def _move_j_collision(self) -> Tron2MoveJCollisionCheck:
        if self.collision_xml is None:
            raise RuntimeError("No collision geometry was configured")
        return Tron2MoveJCollisionCheck(self._joint_names, self.collision_xml)

    def check_move_j(self, joint_q_rad, target_q_rad, openings: tuple[float, float]) -> None:
        """Reject self-collision without changing any measured joints or the IK result."""
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        target = _vector(target_q_rad, 14, "MoveJ target_q_rad")
        self._move_j_collision.check(measured, target, openings)

    def solve(self, side: str, xyz_m, wxyz, joint_q_rad) -> list[float]:
        """Return native q14, retaining the other arm's SDK-measured joint angles."""
        if side not in _ARM_SLICES:
            raise ValueError("side must be left or right")
        xyz = _vector(xyz_m, 3, "target xyz_m")
        quat = _vector(wxyz, 4, "target wxyz")
        quat = Rotation.from_quat(quat, scalar_first=True).as_quat(scalar_first=True)
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        arm = _ARM_SLICES[side]
        active = self._qpos_addresses[arm]
        lower, upper = self._bounds[side]
        seed = np.clip(measured[arm], lower, upper)
        measured_qpos = self._configuration(measured)
        posture_qpos = measured_qpos.copy()
        posture_qpos[active] = seed

        configuration = mink.Configuration(self._model)
        site = self._sites[side]
        tcp = mink.FrameTask(
            self._model.site(site).name,
            "site",
            position_cost=1.0,
            orientation_cost=float(np.linalg.norm(_WRIST_TO_SDK_TCP_M)),
            lm_damping=0.001,
        )
        tcp.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat), xyz))
        posture = mink.PostureTask(self._model, cost=_POSTURE_COST)
        posture.set_target(posture_qpos)
        tasks = (tcp, posture)
        constraints = (self._freeze[side],)
        limits = (self._limit[side],)

        def residual() -> tuple[float, float]:
            data = configuration.data
            position = float(np.linalg.norm(data.site_xpos[site] - xyz))
            dot = abs(float(self._site_wxyz(data, site) @ quat))
            rotation = math.degrees(2.0 * math.acos(min(1.0, dot)))
            return position, rotation

        def fit(initial: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
            current = initial.copy()
            qpos = measured_qpos.copy()
            qpos[active] = current
            configuration.update(qpos)
            best = (current, residual())
            for _ in range(_MAX_ITERATIONS):
                if _precise(best[1]):
                    break
                try:
                    velocity = mink.solve_ik(
                        configuration,
                        tasks,
                        _IK_DT,
                        solver="daqp",
                        damping=_QP_DAMPING,
                        limits=limits,
                        constraints=constraints,
                    )
                except mink.NoSolutionFound:
                    break
                integrated = configuration.integrate(velocity, _IK_DT)
                next_arm = np.clip(integrated[active], lower, upper)
                if np.max(np.abs(next_arm - current)) < 1e-8:
                    break
                # Restore the exact measured frozen axes each iteration. Clip
                # only the commanded arm to absorb QP floating-point tolerance.
                qpos[active] = next_arm
                configuration.update(qpos)
                current = next_arm
                errors = residual()
                if _precise(errors) or _excess(errors) < _excess(best[1]):
                    best = (current, errors)
            return best

        primary = fit(seed)
        selected = primary
        if not _precise(primary[1]):
            candidates = [primary]
            tried = [seed]
            for initial in _starts(seed, lower, upper):
                if any(np.allclose(initial, previous, rtol=0.0, atol=1e-8) for previous in tried):
                    continue
                tried.append(initial)
                candidates.append(fit(initial))
            valid = [candidate for candidate in candidates if _excess(candidate[1]) <= 1.0]
            if not valid:
                _, errors = min(candidates, key=lambda candidate: _excess(candidate[1]))
                raise IKUnreachable(side, *errors)
            selected = min(
                valid,
                key=lambda candidate: (
                    not _precise(candidate[1]),
                    np.linalg.norm(candidate[0] - measured[arm]),
                ),
            )

        command = measured[:14].copy()
        command[arm] = selected[0]
        return command.tolist()
