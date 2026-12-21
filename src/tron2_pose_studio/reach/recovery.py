"""Independent, constrained IK retry for single targets, with no change to the requested pose."""

from concurrent.futures import CancelledError
from itertools import islice, product

import mujoco as mj
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

# Same lever arm as the primary Mink and native solvers (metres per radian).
WEIGHT = 0.215**2


def initial_guesses(e, xyz, data, cancel):
    """Search all seven joints independently of the shoulder decomposition."""
    yield e.task.start
    corners = np.array(list(product((0.0, 1.0), repeat=7)))
    interior = qmc.Sobol(7, seed=193).random_base2(10)
    # Include faces as well as the interior. Clipping here only constructs
    # numerical starting guesses, never target poses or commands.
    faces = np.clip(interior * 3 - 1, 0, 1)
    unit = np.vstack((corners, interior, faces))
    qs = e.lo + unit * (e.hi - e.lo)
    if e.task.wrist is not None:
        span = np.maximum(0.0, e.task.wrist - abs(qs[:, 5]))
        qs[:, 6] = np.clip(qs[:, 6], -span, span)
    qs = np.clip(qs, e.lo, e.hi)
    qs = qs[e.world.within(qs)]
    # Rank by SDK TCP translation and rotation, so a nearby point with the
    # opposite tool direction does not crowd out better initial guesses.
    points = np.empty((len(qs), 3))
    rotations = np.empty((len(qs), 3, 3))
    for i, q in enumerate(qs):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        data.qpos[e.ids] = q
        mj.mj_kinematics(e.m, data)
        points[i] = data.site_xpos[e.site.id]
        rotations[i] = data.site_xmat[e.site.id].reshape(3, 3)
    dp = points - (xyz - e.task.shift)
    angles = np.arccos(np.clip((np.einsum("nij,ij->n", rotations, e.task.goal) - 1) / 2, -1, 1))
    distance = np.sum(dp**2, axis=1)
    # Interleave position-only seeds to preserve distinct elbow/wrist branches.
    pose = np.argsort(distance + WEIGHT * angles**2)[:12]
    near = np.argsort(distance)[:12]
    for i in dict.fromkeys(np.column_stack((pose, near)).flat):
        yield qs[i]
    yield from islice(e.seeds(xyz), 4)


def recover(e, xyz, cancel):
    """Minimize pose error with the MuJoCo site Jacobian. Recheck on the full scene."""
    task, model = e.task, e.m
    data = mj.MjData(model)
    site = e.site.id
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    target = xyz - task.shift
    goal = task.goal
    constraints = []
    if task.wrist is not None:
        A = np.zeros((2, 7))
        A[:, 5:] = [[1, 1], [1, -1]]
        constraints.append(LinearConstraint(A, -task.wrist, task.wrist))

    def objective(q):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        data.qpos[e.ids] = q
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_jacSite(model, data, jacp, jacr, site)
        dp = data.site_xpos[site] - target
        dr = Rotation.from_matrix(data.site_xmat[site].reshape(3, 3) @ goal.T).as_rotvec()
        loss = (dp @ dp + WEIGHT * (dr @ dr)) * 0.5
        gradient = (dp @ jacp + WEIGHT * dr @ jacr)[e.dofs]
        return loss, gradient

    seen = []
    for q0 in initial_guesses(e, xyz, data, cancel):
        fit = minimize(
            objective,
            q0,
            method="SLSQP",
            jac=True,
            bounds=task.bounds.T,
            constraints=constraints,
            options={"maxiter": 70, "ftol": 1e-13},
        )
        q = fit.x
        if not e.world.endpoint(q, xyz):
            continue
        # Match the primary refinement thresholds even when SLSQP stops early.
        data.qpos[e.ids] = q
        mj.mj_kinematics(model, data)
        if np.linalg.norm(data.site_xpos[site] - target) > 0.0001:
            continue
        ok = e.world.valid(q)
        if ok:
            yield q, True
            return
        if not any(np.max(abs(q - r)) <= np.deg2rad(0.5) for r in seen):
            seen.append(q)
            yield q, False
