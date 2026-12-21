"""Isaac-only joint references for the public overlay. No hardware transport."""

import json
from pathlib import Path

import numpy as np

NAMES = json.loads(Path(__file__).with_name("joints.json").read_text()) + ["head_pitch_Joint", "head_yaw_Joint"]


def interpolate(start, goal, seconds):
    count = max(1, round(300 * seconds))
    delta = goal - start
    for i in range(1, count + 1):
        x = i / count
        yield start + delta * (x * x * (3 - 2 * x))


class PositionArm:
    label = "Isaac PD"

    def __init__(self, q):
        self.cmd = np.zeros((5, 16), dtype=np.float32)
        self.prepare_episode(q)

    def prepare_episode(self, q):
        self.cmd[0] = q
        self.head_active = False
        self.head_error = self.head_receipt = None
        self.stop()

    @property
    def active(self):
        return self.mode != "idle"

    def stop(self):
        self.mode = "idle"
        self.error = self.receipt = None
        self.samples = iter(())

    def start(self, method, rows, duration):
        self.stop()
        if method == "MoveJ":
            self.samples = interpolate(self.cmd[0, :14].copy(), rows[-1, :14], duration)
        elif method == "ServoJ":
            self.samples = iter(rows[:, :14])
        else:
            raise ValueError(method)
        self.mode = method

    def move_h(self, pitch, yaw, duration):
        self.head = interpolate(self.cmd[0, 14:].copy(), np.array([pitch, yaw]), duration)
        self.head_active = True

    def move_p(self, side, target, duration):
        self.stop()
        self.error = "Native Cartesian execution requires the LimX arm backend"

    move_l = move_p

    def tick(self, state, policy=None):
        if self.head_active:
            row = next(self.head, None)
            if row is None:
                self.head_active = False
            else:
                self.cmd[0, 14:] = row
        if self.active:
            row = next(self.samples, None)
            if row is None:
                self.stop()
            else:
                self.cmd[0, :14] = row
        elif policy is not None:
            self.cmd[0, :14] = policy

    def close(self):
        self.stop()
