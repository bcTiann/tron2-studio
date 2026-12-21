"""Headless Isaac Lab test of the TRON2 gripper with a freely moving block.

Run from the RoboDojo root with python -m scripts.check_tron2_grip.
Only this test fixture knows the block pose. Neither controller receives it.
"""

import json
import math
import os
from contextlib import closing

from isaaclab.app import AppLauncher


def run():
    import carb
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from env.robot_manager.robot_config.tron2 import get_robot_config
    from env.robot_manager.robot_config.tron2_gripper import Tron2Grippers
    from env.robot_manager.tron2_grip import PHYSICS_HZ, make_gripper_pair

    torch.set_num_threads(1)
    hz = PHYSICS_HZ
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=1 / hz, render_interval=100, device="cpu", gravity=(0., 0., 0.)
    ))
    cfg = get_robot_config()
    cfg.prim_path = "/World/Robot"
    robot = cfg.class_type(cfg)
    width = float(os.environ.get("BLOCK_WIDTH_MM", 32)) / 1000
    block = RigidObject(RigidObjectCfg(
        prim_path="/World/Block",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., 4.)),
        spawn=sim_utils.CuboidCfg(
            size=(0.024, width, 0.024),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        ),
    ))
    sim.reset()
    root = robot.root_physx_view
    ids = torch.tensor([0], dtype=torch.int32)
    grips = Tron2Grippers(robot.joint_names)
    pitch = robot.joint_names.index("proximal_pitch_R_Joint")
    pads = [robot.body_names.index(f"grasper_R_jaw_{name}_Link") for name in ("right", "left")]
    rest = robot.data.default_joint_pos.clone()
    goal = rest.clone()
    efforts = torch.zeros_like(goal)
    robot.write_joint_state_to_sim(rest, torch.zeros_like(rest))
    root.set_dof_position_targets(goal, ids)
    sim.forward()
    sim.physics_sim_view.update_articulations_kinematic()

    def fixture_center():
        tf = root.get_link_transforms()[0, pads]
        rot = tf[0, [6, 3, 4, 5]]
        offset = quat_apply(rot[None], torch.tensor([[0., 0., -0.028]]))[0]
        return tf[:, :3].mean(0) + offset, rot

    center, orientation = fixture_center()
    block.write_root_pose_to_sim(torch.cat([center, orientation])[None])
    measurements = {}
    captured = None
    peak_slip = 0.0
    with closing(make_gripper_pair(hz)) as pair:
        pair.command(0, 95)
        pair.command(1, 0, speed=65, force=35)
        for i in range(3 * hz + 1):
            # Let the fingers close without a supporting fixture, then apply gravity
            # to the whole scene before lifting with the shoulder position drive.
            t = i / hz
            if i == hz:
                sim.physics_sim_view.set_gravity(carb.Float3(0., 0., -9.81))
            if 1.2 <= t <= 2.0:
                progress = (t - 1.2) / 0.8
                goal[0, pitch] = rest[0, pitch] - 0.09 * (1 - math.cos(math.pi * progress))
                root.set_dof_position_targets(goal, ids)
            if i == 5 * hz // 2:
                pair.command(1, 95, speed=65, force=35)
            q = root.get_dof_positions()[0].numpy()
            efforts[0, grips.drives[0]], efforts[0, grips.drives[1]] = pair.advance(q[grips.drives])
            if (hz <= i <= 5 * hz // 2 and i % 12 == 0) or i == 3 * hz:
                pos = block.root_physx_view.get_transforms()[0, :3]
                hand, rotation = fixture_center()
                local = quat_apply_inverse(rotation[None], (pos - hand)[None])
                if captured is None:
                    captured = local.clone()
                if i <= 5 * hz // 2:
                    peak_slip = max(peak_slip, float((local - captured).norm()) * 1000)
            if i in (hz, 2 * hz, 5 * hz // 2, 3 * hz):
                measurements[t] = {
                    "block_dz_mm": round(float(pos[2] - center[2]) * 1000, 3),
                    "hand_dz_mm": round(float(hand[2] - center[2]) * 1000, 3),
                    "relative_mm": round(float((pos - hand).norm()) * 1000, 3),
                    "opening_pct": round(float(grips.opening(q)[1]) * 100, 3),
                }
            if i >= hz:
                gravity = root.get_gravity_compensation_forces()
                gravity[0, grips.drives] = 0
                root.set_dof_actuation_forces(efforts + gravity, ids)
            else:
                root.set_dof_actuation_forces(efforts, ids)
            sim.physics_sim_view.step(1 / hz)
        print("LIFT", type(pair).__name__, width, "peak_slip_mm", round(peak_slip, 3), json.dumps(measurements), flush=True)
    held = measurements[2.5]
    assert held["hand_dz_mm"] > 50 and held["block_dz_mm"] > 50
    assert peak_slip < 2 and measurements[3]["relative_mm"] > 100


if __name__ == "__main__":
    app = AppLauncher(headless=True, device="cpu", kit_args=(
        "--/renderer/multiGpu/enabled=false --/app/settings/persistent=false "
        "--/app/runLoops/main/rateLimitEnabled=false"
    )).app
    try:
        run()
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
