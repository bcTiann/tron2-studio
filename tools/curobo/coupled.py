"""TRON2 wrist projection for the vendored cuRobo LM, offline IK only."""

import math

import numpy as np
import torch
from curobo._src.solver.seed_ik.seed_ik_solver import SeedIKSolver

R = math.pi / 2 - 0.03
# Round inward one FP32 ULP to cover the last subtraction in the projection.
R32 = float(np.nextafter(np.float32(R), np.float32(0)))


def project(q, cap):
    # Orthogonal axes q6+q7, q6-q7 turn the diamond into a square.
    # On the two cap edges, recompute y from the *original* y.
    x, y = q[..., 5], q[..., 6]
    u = (x + y).clamp(-R32, R32)
    v = (x - y).clamp(-R32, R32)
    px = ((u + v) * 0.5).clamp(-cap, cap)
    radius = R32 - px.abs()
    py = y.clamp(-radius, radius)
    return torch.cat((q[..., :5], px[..., None], py[..., None]), -1)


class CoupledLM(SeedIKSolver):
    def __init__(self, config):
        super().__init__(config)
        assert self.joint_names[-2:] in [
            [f"wrist_pitch_{s}_Joint", f"wrist_roll_{s}_Joint"] for s in "LR"
        ]
        self.cap = float(self.action_max[5])
        assert float(self.action_min[5]) == -self.cap and self.cap < R32
        assert float(self.action_max[6]) >= R32 and float(self.action_min[6]) <= -R32

    def _generate_seed_configs(self, batch_size, seed_config=None):
        q = super()._generate_seed_configs(batch_size, seed_config)
        return project(q, self.cap)

    def _setup_lm_step(self, *args, **kwargs):
        native_step = super()._setup_lm_step(*args, **kwargs)

        def step(state):
            q, predicted = native_step(state)
            with torch.no_grad():
                trial = project(q, self.cap)
                d = trial - state.joint_position_in
                # m(0)-m(d) for the actual step, not the full Cholesky step.
                jd = torch.bmm(state.jacobian, d.unsqueeze(-1)).squeeze(-1)
                red = -(state.jTerror * d).sum(-1) - 0.5 * jd.square().sum(-1)
                changed = (trial[:, 5:] != q[:, 5:]).any(-1)
                # cuRobo uses a signed ratio. A non-descent prediction must
                # not make a worsening trial look successful.
                projected = torch.where(red > 0.0, red, torch.inf)
                return trial, torch.where(changed, projected, predicted)

        return step
