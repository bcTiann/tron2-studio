"""Reference waypoints and feedback-dependent Prepare and Park planning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ik import _OEM_BOUNDS_RAD

PARK_RAD = np.deg2rad([0, 0, 85, 0, 0, 0, 0, 0, 0, -85, 0, 0, 0, 0])

OPENPI = "openpi_prepare"
PARK = "park"


@dataclass(frozen=True)
class ArmMove:
    goal: tuple[float, ...]
    duration: float
    label: str
    axes: slice


def near(measured, target):
    return bool(np.max(np.abs(np.asarray(measured) - target)) <= np.deg2rad(1.0))


def openpi_folded_start(q14) -> bool:
    # OEM tron2_env checks both shoulder pitch and elbow before looking at TCP Z.
    return all(abs(q14[index]) < limit for index, limit in ((0, 0.1), (7, 0.1), (3, 0.2), (10, 0.2)))


def park_retract_move(q14, tcp) -> ArmMove | None:
    if tcp is None:
        return None
    target = list(q14)
    for start, side, xyz in ((0, "left", tcp.left_pos), (7, "right", tcp.right_pos)):
        if xyz[0] > 0.35 and q14[start + 3] > -0.8:
            # Raise and bend forward-reaching extended arms before the lateral move.
            target[start] = max(_OEM_BOUNDS_RAD[side][0][0], q14[start] - 0.30)
            target[start + 3] = -0.8
    return ArmMove(tuple(target), 3.0, "前伸手臂抬高并收肘", slice(0, 14)) if target != list(q14) else None


@dataclass(frozen=True)
class PreparePath:
    key: str
    title: str
    arms: tuple[tuple[float, ...], ...]  # First pose is a reference for resuming a known path.
    durations: tuple[float, ...]
    labels: tuple[str, ...]
    moving_axes: tuple[slice, ...]
    description: str

    def stage(self, q14) -> int | None:
        measured = np.asarray(q14)
        return next(
            (index for index in reversed(range(len(self.arms))) if near(measured, self.arms[index])), None
        )

    def needs_tcp(self, q14) -> bool:
        return self.stage(q14) is None and (self.key == PARK or not openpi_folded_start(q14))

    def plan(self, q14, tcp=None) -> tuple[ArmMove, ...]:
        transitions = tuple(
            ArmMove(*step)
            for step in zip(
                self.arms[1:],
                self.durations,
                self.labels,
                self.moving_axes,
                strict=True,
            )
        )
        stage = self.stage(q14)
        if stage is not None:
            return transitions[stage:]
        if self.key == PARK:
            retract = park_retract_move(q14, tcp)
            return (retract, *transitions) if retract else transitions

        finish = transitions[-1]
        both_arms = slice(0, 14)
        low_tcp = tcp is not None and min(tcp.left_pos[2], tcp.right_pos[2]) < -0.60
        if openpi_folded_start(q14) or low_tcp:
            return ArmMove(_OPENPI_INTERMEDIATE, 2.0, "双臂侧展", both_arms), finish
        return (finish,)


# OEM waypoint: limxdynamics/tron2_env, transport/websocket.py, _second_joint.
# OEM target: limxdynamics/tron2_openpi, configs/deploy/candy_client.yaml, init_joints.
_OPENPI_INTERMEDIATE = (
    0.000999913,
    -0.00449967,
    1.482,
    -1.57,
    0.0036,
    0.00289989,
    -0.00160009,
    0.0415001,
    0.1279,
    -1.4808,
    -1.57,
    -0.00739986,
    0.0151,
    -0.0624998,
)
_OPENPI_READY = (
    0.026899,
    0.2612,
    -0.02709991,
    -1.5477003,
    0.265,
    0.0180999,
    -0.0614999,
    0.008999,
    -0.269,
    0.02069998,
    -1.5567001,
    -0.254,
    -0.02309972,
    0.06469989,
)
PREPARE_PATHS = {
    OPENPI: PreparePath(
        OPENPI,
        "原厂 OpenPI",
        (tuple(PARK_RAD), _OPENPI_INTERMEDIATE, _OPENPI_READY),
        (2.0, 2.0),
        ("双臂侧展", "双臂前伸至 Candy 待命位"),
        (slice(0, 14), slice(0, 14)),
        "原厂 Candy 示例，执行前确认双臂及桌面净空。",
    ),
    PARK: PreparePath(
        PARK,
        "回停车位",
        (_OPENPI_READY, _OPENPI_INTERMEDIATE, tuple(PARK_RAD)),
        (4.0, 4.0),
        ("双臂侧展离开前方", "双臂垂落至开机停车位"),
        (slice(0, 14), slice(0, 14)),
        "侧展后垂臂。当前手臂前伸且肘部伸开时，先抬高并收肘。",
    ),
}
