"""TRON2 Arm and Head plugins with eight explicit Isaac Lab substeps per control tick."""

import os
from contextlib import contextmanager

import numpy as np

from ..robot_config.tron2_gripper import Tron2Grippers
from ..tron2_grip import make_gripper_pair, PHYSICS_HZ

from .position import NAMES, PositionArm
from .properties14 import checked


def make_arm(q):
    backend = os.environ.get("TRON2_ARM_BACKEND", "position")
    if backend == "position":
        return PositionArm(q)
    if backend == "limx":
        from .controller import Arm
        return Arm(q)
    raise ValueError(f"Unknown TRON2_ARM_BACKEND: {backend!r}")



CONTROL_HZ = 300
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ


class ArmSimulation:
    def __init__(self, env):
        import torch
        from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
        from isaaclab.utils.types import ArticulationActions

        self.bot = bot = env.robot_manager.robot_key[0]
        self.view = view = bot.root_physx_view
        self.step = env.sim.sim.physics_sim_view.step
        self.world = torch.tensor([0], dtype=torch.int32)
        self.feedback_ids = [bot.joint_names.index(n) for n in NAMES]
        ids = self.feedback_ids
        self.ids = torch.tensor(ids)
        checked(view, ids[:14], NAMES, True)
        self.q = view.get_dof_positions()
        self.v = view.get_dof_velocities()
        if self.q.device.type != "cpu" or self.q.shape != (1, len(bot.joint_names)):
            raise ValueError("TRON2 Arm needs one CPU articulation")
        self.drive = torch.zeros_like(self.q)
        self.pos = self.q.numpy()[0]
        self.feedback = np.zeros((3, 16), dtype="f4")
        # Match the USD effort caps to controller order. Gains and feedforward
        # come from the plugin, including the very first command after reset.
        caps = []
        for group, indices in (("arms", ids[:14]), ("head", ids[14:])):
            existing = bot.actuators[group]
            order = [list(map(int, existing.joint_indices)).index(i) for i in indices]
            caps.append(existing.effort_limit[:, order])
        self.motor = IdealPDActuator(
            cfg=IdealPDActuatorCfg(joint_names_expr=NAMES, stiffness=0.0, damping=0.0),
            joint_names=NAMES,
            joint_ids=self.ids,
            num_envs=1,
            device="cpu",
            effort_limit=torch.cat(caps, dim=1),
        )
        self.action = ArticulationActions()
        self.steps = self.fraction = 0
        self.policy_rows = None
        self.restore = []
        self.finger_ids = Tron2Grippers(bot.joint_names).drives
        self.fingers = make_gripper_pair(PHYSICS_HZ)
        self.arm = None
        try:
            bot.release_fingers()
            self.fingers.policy(bot.data.joint_pos_target.numpy()[0, self.finger_ids])
            q0 = self.pos[self.feedback_ids]
            self.arm = getattr(env, "_parked_arm", None)
            env._parked_arm = None
            self.reused = False
            if self.arm is not None:
                try:
                    self.arm.prepare_episode(q0)
                except (RuntimeError, OSError) as exc:
                    print(f"TRON2 reset fallback: {exc}", flush=True)
                    self.arm.close()
                    self.arm = None
                else:
                    self.reused = True
            if self.arm is None:
                self.arm = make_arm(q0)
                self.arm.prepare_episode(q0)
            if isinstance(self.arm, PositionArm):
                for dest, read in ((3, view.get_dof_stiffnesses), (4, view.get_dof_dampings)):
                    self.arm.cmd[dest] = read()[0, ids].numpy()
            self.command = torch.from_numpy(self.arm.cmd).unsqueeze(1).unbind(0)
            # Disable implicit drives on the 16 controlled axes. Finger drives already have zero gains.
            for read, write in (
                (view.get_dof_stiffnesses, view.set_dof_stiffnesses),
                (view.get_dof_dampings, view.set_dof_dampings),
            ):
                prop = read().clone()
                self.restore.append((write, prop.clone()))
                prop[0, ids] = 0
                write(prop, self.world)
            bot.arm_plugin_active = True
            # Damping alone until the first MoveH. Keep the configured reset view.
            self.last_head = bot.data.joint_pos_target.numpy()[0, ids[14:]].copy()
            self.move_head(self.last_head)
        except BaseException:
            self.close()
            raise

    def move_head(self, goal):
        measured = self.pos[self.feedback_ids[14:]]
        duration = max(0.15, float(np.max(abs(goal - measured))) / 0.8)
        self.arm.move_h(*goal, duration)

    def advance(self, target, count=SUBSTEPS, policy=False):
        goal = target.numpy()[0, self.feedback_ids[:14]] if policy else None
        if policy:
            self.fingers.policy(target.numpy()[0, self.finger_ids])
            head = target.numpy()[0, self.feedback_ids[14:]]
            if not np.array_equal(head, self.last_head):
                self.move_head(head)
                self.last_head = head.copy()
        q, v, tau, kp, kd = self.command
        a, b = self.finger_ids
        for _ in range(count):
            # Arms, head and fingers use the same pre-step state. Join before PhysX.
            work = self.fingers.begin((self.pos[a], self.pos[b]))
            try:
                if self.steps % SUBSTEPS == 0:
                    self.feedback[0] = self.pos[self.feedback_ids]
                    self.feedback[1] = self.v.numpy()[0, self.feedback_ids]
                    self.feedback[2] = self.motor.applied_effort[0].numpy()
                    if policy and self.policy_rows is not None:
                        tick = (self.steps - self.policy_start) // SUBSTEPS
                        goal = self.policy_rows[min(tick, len(self.policy_rows) - 1)]
                    self.arm.tick(self.feedback, goal)
                    self.motor.stiffness.copy_(kp)
                    self.motor.damping.copy_(kd)
                # compute() replaces fields on the action, so set them each substep.
                self.action.joint_positions = q
                self.action.joint_velocities = v
                self.action.joint_efforts = tau
                if isinstance(self.arm, PositionArm):
                    tau.copy_(self.view.get_gravity_compensation_forces().index_select(1, self.ids))
                self.motor.compute(
                    self.action, self.q.index_select(1, self.ids), self.v.index_select(1, self.ids)
                )
                self.drive.index_copy_(1, self.ids, self.motor.applied_effort)
            finally:
                efforts = self.fingers.finish(work)
            drive = self.drive.numpy()[0]
            drive[a], drive[b] = efforts
            self.view.set_dof_actuation_forces(self.drive, self.world)
            self.step(1 / PHYSICS_HZ)
            self.q = self.view.get_dof_positions()
            self.v = self.view.get_dof_velocities()
            self.pos = self.q.numpy()[0]
            self.steps += 1

    @contextmanager
    def timed_policy(self, rows):
        """Feed one 14-axis row per servo tick, then hold the endpoint during settling."""
        if self.policy_rows is not None or self.steps % SUBSTEPS:
            raise RuntimeError("Expected an unused servo tick boundary")
        if rows.ndim != 2 or rows.shape[1] != 14 or not len(rows) or not np.isfinite(rows).all():
            raise ValueError("Expected finite 14-axis ServoJ samples")
        self.policy_rows = rows
        self.policy_start = self.steps
        try:
            yield
        finally:
            self.policy_rows = None

    def policy_step(self, dt):
        # A 250 Hz outer loop alternates 9 and 10 substeps without losing time.
        self.fraction += dt * PHYSICS_HZ
        count = round(self.fraction)
        self.fraction -= count
        self.advance(self.bot.data.joint_pos_target, count, policy=True)
        return count / PHYSICS_HZ

    def close(self):
        self.fingers.close()
        if self.arm is not None:
            self.arm.close()
        self.bot.arm_plugin_active = False
        self.drive.zero_()
        self.view.set_dof_actuation_forces(self.drive, self.world)
        for write, original in self.restore:
            write(original, self.world)
