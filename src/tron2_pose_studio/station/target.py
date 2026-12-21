"""Canonical target is the SDK TCP with a tool-axis orientation in base_Link."""

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from ..tcp import SDK_FROM_TOOL


def angles(rotation):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        yaw, pitch, roll = rotation.as_euler("ZYX", degrees=True)
    return [pitch, yaw, roll]


def turn(pyr):
    p, y, r = pyr
    return Rotation.from_euler("ZYX", [y, p, r], degrees=True)


class Target:
    pivot = "grasp"
    offset = 42.0
    frame = "table"

    manual = None

    def bind_joints(self, side, q, point, wrist):
        """Update the TCP from FK and remember the chosen redundant posture."""
        self.tool = Rotation.from_matrix(wrist) * SDK_FROM_TOOL
        self.tcp = point - self.shift
        self.pyr = angles(self.axes.inv() * self.tool)
        self.manual = (side, np.array(q, copy=True), self.arm_key())

    def arm_key(self):
        return (*self.tcp, *self.tool.as_quat(), self.offset)

    def manual_joints(self, side):
        if self.manual is None:
            return None
        saved_side, q, key = self.manual
        if side != saved_side or key != self.arm_key():
            self.manual = None
            return None
        return q

    def bound_joints(self, side, limits):
        q = self.manual_joints(side)
        if q is None:
            return None
        lo, hi = limits.arm(side)
        if (
            np.any(q < lo)
            or np.any(q > hi)
            or (limits.wrist is not None and np.abs(q[5:]).sum() > limits.wrist + 1e-12)
        ):
            self.manual = None
            return None
        return q

    def __init__(self, height):
        self.height = height
        self.origin = np.array([0.0, 0.0, height])
        self.axes = Rotation.identity()
        self.edit([40, 10, 3.5, 45, 0, 0])

    @property
    def shift(self):
        return self.tool.apply([self.offset / 1000, 0, 0])

    @property
    def grasp(self):
        return self.tcp + self.shift

    @property
    def point(self):
        return self.grasp if self.pivot == "grasp" else self.tcp

    @property
    def wrist(self):
        return self.tool * SDK_FROM_TOOL.inv()

    def coordinates(self):
        return [*(self.axes.inv().apply(self.point - self.origin) * 100), *self.pyr]

    def edit(self, values):
        self.pyr = list(values[3:])
        self.tool = self.axes * turn(self.pyr)
        self.place(self.origin + self.axes.apply(np.array(values[:3]) * 0.01))

    def place(self, point):
        self.tcp = np.array(point) - (self.shift if self.pivot == "grasp" else 0)

    def reference(self, frame):
        self.frame = frame
        self.origin = (
            self.point.copy()
            if frame == "tool"
            else np.array([0.0, 0.0, self.height if frame == "table" else 0])
        )
        self.axes = self.tool if frame == "tool" else Rotation.identity()
        self.pyr = angles(self.axes.inv() * self.tool)

    def drag(self, point, tool):
        self.tool = tool
        self.pyr = angles(self.axes.inv() * tool)
        self.place(point)

    def retip(self, offset):
        point = self.point
        self.offset = offset
        self.place(point)

    def goal(self):
        return tuple((self.grasp - [0, 0, self.height]) * 100), tuple(angles(self.tool))
