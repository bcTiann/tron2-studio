"""Offline arm envelopes. Joint order is SDK feedback order, head pitch then yaw."""

from dataclasses import dataclass
from math import pi

import numpy as np

from ..ik import _OEM_BOUNDS_RAD


@dataclass(frozen=True)
class Limits:
    name: str
    lower: tuple
    upper: tuple
    wrist: float | None

    def __post_init__(self):
        lo, hi = np.array(self.lower), np.array(self.upper)
        if (
            lo.shape != (16,)
            or hi.shape != (16,)
            or not np.isfinite([lo, hi]).all()
            or (lo >= hi).any()
            or (abs(lo) > 2 * pi).any()
            or (abs(hi) > 2 * pi).any()
        ):
            raise ValueError("Invalid joint bounds")
        if self.wrist is not None:
            if not 0 < self.wrist <= 4 * pi:
                raise ValueError("Invalid coupling")
            near = np.clip(np.zeros(16), lo, hi)
            if max(abs(near[5:7]).sum(), abs(near[12:14]).sum()) >= self.wrist:
                raise ValueError("Empty wrist domain")

    @classmethod
    def custom(cls, lower, upper, wrist):
        return cls(
            "custom",
            tuple(np.deg2rad(lower)),
            tuple(np.deg2rad(upper)),
            None if wrist is None else float(np.deg2rad(wrist)),
        )

    def arm(self, side):
        i = 0 if side == "left" else 7
        return np.array([self.lower[i : i + 7], self.upper[i : i + 7]])

    def dynamic(self, q):
        box = np.array([self.lower, self.upper])
        if self.wrist is not None:
            for i, j in ((5, 6), (6, 5), (12, 13), (13, 12)):
                span = max(0, self.wrist - abs(q[j]))
                box[:, i] = np.clip(box[:, i], -span, span)
        return box

    def accepts(self, q):
        q = np.asarray(q)
        return bool(
            q.shape == (16,)
            and ((q >= self.lower) & (q <= self.upper)).all()
            and (self.wrist is None or all(abs(q[i : i + 2]).sum() <= self.wrist + 1e-12 for i in (5, 12)))
        )

    def project(self, q):
        """Only for an explicitly edited simulation. Keep J6 where possible."""
        q = np.clip(q, self.lower, self.upper)
        if self.wrist is not None:
            for i in (5, 12):
                budget = self.wrist - abs(np.clip(0.0, self.lower[i + 1], self.upper[i + 1]))
                q[i] = np.clip(q[i], -budget, budget)
                budget = self.wrist - abs(q[i])
                q[i + 1] = np.clip(q[i + 1], -budget, budget)
        return tuple(q)


# Applied only to measured starts, never to targets, paths or stability tests.
START_MARGIN = np.deg2rad(1.0) + 1e-12


def planning_start(q, limits):
    """Clip up to one degree of feedback overshoot. Keep the measured pose intact."""
    raw = np.asarray(q, dtype=float)
    if raw.shape != (16,) or not np.isfinite(raw).all():
        raise ValueError("Invalid joint feedback")
    if limits.accepts(q):
        return tuple(q)
    bounded = np.clip(raw, limits.lower, limits.upper)
    if np.max(abs(bounded - raw)) > START_MARGIN:
        raise ValueError("Outside joint limits")
    if limits.wrist is not None:
        for i in (5, 12):
            if abs(raw[i : i + 2]).sum() - limits.wrist > START_MARGIN:
                raise ValueError("Outside wrist coupling")
            pair = bounded[i : i + 2]
            excess = abs(pair).sum() - limits.wrist
            if excess > 0:
                # Split the correction, respecting asymmetric custom joint bounds.
                floor = np.clip(0.0, limits.lower[i : i + 2], limits.upper[i : i + 2])
                room = abs(pair) - abs(floor)
                trim = np.clip(excess / 2, max(0, excess - room[1]), min(excess, room[0]))
                pair -= np.sign(pair) * [trim, excess - trim]
    if np.max(abs(bounded - raw)) > START_MARGIN or not limits.accepts(bounded):
        raise ValueError("Outside start tolerance")
    return tuple(bounded)


# DACH_TRON2A 2.8.7: manipulation_base_v2 arrays plus estimated wrist margin.
CURRENT = Limits(
    "current",
    (
        -3.14159,
        -0.15,
        -3.66519,
        -2.61799,
        -1.7453292519943295,
        -pi / 4,
        -pi / 2,
        -3.14159,
        -2.96706,
        -1.4835298641951802,
        -2.61799,
        -1.3962634,
        -pi / 4,
        -pi / 2,
        -pi / 4,
        -1.57,
    ),
    (
        2.60054,
        2.96706,
        1.4835298641951802,
        pi / 6,
        1.3962634,
        pi / 4,
        pi / 2,
        2.60054,
        0.15,
        3.66519,
        pi / 6,
        1.7453292519943295,
        pi / 4,
        pi / 2,
        pi / 3,
        1.57,
    ),
    pi / 2 - 0.03,
)
LEGACY = Limits(
    "legacy",
    *[
        (*_OEM_BOUNDS_RAD["left"][i], *_OEM_BOUNDS_RAD["right"][i], *head)
        for i, head in enumerate((CURRENT.lower[-2:], CURRENT.upper[-2:]))
    ],
    None,
)
