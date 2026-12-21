"""Empirical TRON2 gripper drives. Angles in rad, torques in N m, no scene input."""

import math
import os

from .robot_config.tron2_gripper import CLOSED_RAD, OPEN_RAD, drive_from_opening, opening_from_drive

PHYSICS_HZ = 2400
_TRAVEL = OPEN_RAD - CLOSED_RAD
_MAX_EFFORT = 2.0  # robot_grasper.xml, per drive


def _clip(value, limit):
    return max(-limit, min(limit, value))


class _Drive:
    def __init__(self, hz):
        self.hz = hz
        self.last = self.anchor = None
        self.still = 0
        self.holding = False

    def step(self, angle, command):
        opening, speed, force = command
        rate = 0.0 if self.last is None else (angle - self.last) * self.hz
        self.last = angle
        # Match the observed maximum opening even for a 100% request.
        error = drive_from_opening(min(opening, 95) / 100) - angle

        # Measure net motion, so tiny solver oscillations don't retrigger the squeeze.
        if self.anchor is None or abs(angle - self.anchor) > 0.001 * _TRAVEL:
            self.anchor = angle
            self.still = 0
        else:
            self.still += 1
        if error >= -0.011 * _TRAVEL or self.still == 0:
            self.holding = False
        elif self.still >= round(0.040 * self.hz):
            self.holding = True

        if self.holding:
            # Static tests measure a plateau below 20 and above 80. The first
            # net displacement or a release command restores velocity control.
            return -min(_MAX_EFFORT, 0.025 * max(20, force))

        # Empty-travel fit, in strokes/s. Slow proportionally near the goal.
        limit = _TRAVEL * max(1.095, 0.0254 * speed)
        desired_rate = _clip(13.5 * error, limit)
        if abs(error) <= 0.005 * _TRAVEL:
            desired_rate = 0.0
        # Scale velocity feedback down at coarser standalone time steps.
        effort = min(3.5, 0.0025 * self.hz) * (desired_rate - rate)
        return _clip(effort, _MAX_EFFORT)


class ModelPair:
    """Two independent drives. Call once per physics substep, including during hold."""

    def __init__(self, hz=PHYSICS_HZ):
        if not math.isfinite(hz) or hz <= 0:
            raise ValueError(hz)
        self.hz = hz
        self.drives = [_Drive(hz), _Drive(hz)]
        self.commands = [None, None]
        self.moving = False

    def command(self, side, opening, speed=50, force=50):
        values = (opening, speed, force)
        if side not in (0, 1) or not all(0 <= v <= 100 for v in values):
            raise ValueError((side, *values))
        cmd = tuple(round(float(v)) for v in values)
        old = self.commands[side]
        if cmd == old:
            return
        drive = self.drives[side]
        if old is None or old[0] != cmd[0]:
            drive.anchor = None
            drive.holding = False
            drive.still = 0
        self.commands[side] = cmd
        self.moving = True

    def policy(self, targets):
        for side, target in enumerate(targets):
            opening = opening_from_drive(float(target))
            if not math.isfinite(opening):
                raise ValueError(target)
            params = self.commands[side]
            self.command(side, min(100., max(0., opening * 100)), *(params[1:] if params else (50, 50)))

    def advance(self, angles):
        if None in self.commands:
            raise RuntimeError("Both grippers need an initial command")
        a, b = self.drives
        left, right = map(float, angles)
        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError("Expected finite drive angles")
        efforts = a.step(left, self.commands[0]), b.step(right, self.commands[1])
        self.moving = min(a.still, b.still) < 0.15 * self.hz
        return efforts

    # The arm loop also supports asynchronous drives. This model runs inline.
    begin = advance

    @staticmethod
    def finish(result):
        return result

    def close(self):
        pass


def make_gripper_pair(hz=PHYSICS_HZ, *, parallel=True):
    backend = os.environ.get("TRON2_GRIPPER_BACKEND", "model")
    if backend == "model":
        return ModelPair(hz)
    if backend == "firmware":
        from .tron2_fingers import FirmwarePair

        return FirmwarePair(hz, parallel=parallel)
    raise ValueError(f"Unknown TRON2_GRIPPER_BACKEND: {backend!r}")
