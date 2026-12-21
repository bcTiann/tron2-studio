"""Isaac Lab force drives, TRON2A arm gains and robot_grasper.xml rotor inertia."""

from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
import isaaclab.sim as sim_utils

from env.robot_manager.robot_class.tron2 import ASSET, AXES
from env.robot_manager.robot_config.tron2_gripper import JAW_TRAVEL_M_PER_RAD, drive_from_opening, Tron2Grippers


class Tron2(Articulation):
    def configure_physics_substeps(self, dt):
        # Called once by RoboDojo before settling. The policy interval stays
        # unchanged. Standalone Isaac Lab uses its actual physics dt.
        from math import ceil
        from ..tron2_grip import PHYSICS_HZ
        count = max(1, ceil(dt * PHYSICS_HZ))
        self._finger_hz = round(count / dt)
        return count

    def release_fingers(self, env_ids=None):
        pairs = getattr(self, "_finger_pairs", {})
        if isinstance(env_ids, slice):
            env_ids = range(self.num_instances)[env_ids]
        for idx in list(pairs) if env_ids is None else env_ids:
            board = pairs.pop(int(idx), None)
            if board is not None:
                board.close()

    def reset(self, env_ids=None):
        self.release_fingers(env_ids)
        super().reset(env_ids)

    def _write_fingers(self):
        # Standalone Isaac Lab and vector environments. The raw PhysX substep
        # driver owns the same gripper control when ArmSimulation is running.
        import torch
        from ..tron2_grip import make_gripper_pair, PHYSICS_HZ
        if not hasattr(self, "_finger_pairs"):
            self._finger_pairs = {}
            self._finger_ids = Tron2Grippers(self.joint_names).drives
            if not hasattr(self, "_finger_hz"):
                self._finger_hz = round(1 / sim_utils.SimulationContext.instance().get_physics_dt())
                if self._finger_hz < PHYSICS_HZ:
                    import warnings
                    warnings.warn(f"TRON2 finger torque may oscillate at {self._finger_hz} Hz. "
                                  f"Set the physics rate to at least {PHYSICS_HZ} Hz.")
        ids = self._finger_ids
        positions = self.data.joint_pos[:, ids].tolist()
        targets = self.data.joint_pos_target[:, ids].tolist()
        efforts = []
        for i, (q, goal) in enumerate(zip(positions, targets)):
            if i not in self._finger_pairs:
                self._finger_pairs[i] = make_gripper_pair(
                    self._finger_hz, parallel=self.num_instances == 1 and self._finger_hz >= PHYSICS_HZ
                )
            pair = self._finger_pairs[i]
            pair.policy(goal)
            efforts.append(pair.advance(q))
        self.set_joint_effort_target(torch.tensor(efforts, device=self.device), joint_ids=ids)

    def write_settling_efforts(self):
        """Update the two varying efforts between full implicit-drive writes.

        During a reset interval the implicit position/velocity targets are
        constant. PhysX still solves them at every substep. The caller performs
        full writes at both ends, including actuator diagnostics.
        """
        self._write_fingers()
        ids = self.actuators["arms"].joint_indices
        view = self.root_physx_view
        efforts = self.data.joint_effort_target
        efforts[:, ids] = view.get_gravity_compensation_forces()[:, ids]
        view.set_dof_actuation_forces(efforts, self._ALL_INDICES)

    def write_data_to_sim(self):
        if (getattr(self, "settling_efforts_only", False)
                and not self._instantaneous_wrench_composer.active
                and not self._permanent_wrench_composer.active):
            return self.write_settling_efforts()
        if not getattr(self, "arm_plugin_active", False):
            self._write_fingers()
            ids = self.actuators["arms"].joint_indices
            gravity = self.root_physx_view.get_gravity_compensation_forces()
            self.set_joint_effort_target(gravity[:, ids], joint_ids=ids)
        else:
            self.data.joint_effort_target[:, self.actuators["arms"].joint_indices] = 0.0
        super().write_data_to_sim()


def get_robot_config(*, use_joint_friction: bool = True, external_controller: bool = False):
    """Use 2.8.7 joint resistance by default. External PD consumes the controller's own feedforward."""
    def both(values):
        return {f"{axis}_{side}_Joint": v for side in "LR" for axis, v in zip(AXES, values, strict=True)}

    home = both([-0.22, 0.48, 0.0, -1.32, 0.0, 0.48, 0.0])
    home["proximal_roll_R_Joint"] = -0.48
    home.update(head_yaw_Joint=0.0, head_pitch_Joint=0.96)
    # The initial opening matches the 95% simulated open stop, inside the mechanical stop.
    for side in "LR":
        for name, ratio in (
            ("drive", 1),
            ("bar_left", 1),
            ("bar_right", 1),
            ("crank_right", 1),
            ("tip_left", -1),
            ("tip_right", -1),
            ("nut", 0.02),
            ("jaw_left", JAW_TRAVEL_M_PER_RAD),
            ("jaw_right", JAW_TRAVEL_M_PER_RAD),
        ):
            home[f"grasper_{side}_{name}_Joint"] = drive_from_opening(0.95) * ratio

    # DACH_TRON2A, 2.8.7.20261208101919, robot_grasper.xml.
    # PhysX in Isaac Sim 5.x takes dry friction in N m and viscous friction
    # in N m s/rad. Use the MJCF frictionloss for both static and sliding
    # resistance. These are passive torques, separate from the drive Kd.
    dry = both([1.1649, 0.9003, 1.7622, 0.6660, 0.2572, 0.4255, 0.3555]) if use_joint_friction else 0.0
    viscous = both([0.8667, 1.6301, 0.1308, 0.5259, 0.1668, 0.0455, 0.1864]) if use_joint_friction else 0.0
    # DACH_TRON2A/xml/robot_grasper.xml, six revolute joints per side.
    finger_inertia = 0.0005
    arm_drive = IdealPDActuatorCfg if external_controller else ImplicitActuatorCfg
    return ArticulationCfg(
        class_type=Articulation if external_controller else Tron2,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSET / "usd/TRON2.usd"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=home),
        actuators={
            "arms": arm_drive(
                joint_names_expr=[f"{axis}_[LR]_Joint" for axis in AXES],
                stiffness=both([420.0, 420.0, 400.0, 400.0, 300.0, 200.0, 150.0]),
                damping=both([12.0, 12.0, 15.0, 15.0, 10.0, 10.0, 10.0]),
                friction=dry,
                dynamic_friction=dry,
                viscous_friction=viscous,
                armature=both([0.0685894, 0.0685894, 0.0169834, 0.0169834, 0.0166082, 0.0166082, 0.0166082]),
            ),
            "head": ImplicitActuatorCfg(
                joint_names_expr=["head_.*_Joint"], stiffness=300.0, damping=11.0,
                armature=0.0166082, effort_limit_sim=20.0,
            ),
            "grippers": ImplicitActuatorCfg(
                joint_names_expr=["grasper_[LR]_drive_Joint"], stiffness=0.0, damping=0.0,
                armature=finger_inertia, effort_limit_sim=2.0,
            ),
            "rotary_followers": ImplicitActuatorCfg(
                joint_names_expr=["grasper_[LR]_(?:tip_left|tip_right|bar_left|bar_right|crank_right)_Joint"],
                stiffness=0.0, damping=0.0, armature=finger_inertia,
            ),
            "followers": ImplicitActuatorCfg(
                joint_names_expr=["grasper_[LR]_(?!drive_|tip_|bar_|crank_right_).*_Joint"],
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )
