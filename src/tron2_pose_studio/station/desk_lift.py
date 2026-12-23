"""Vertical exit for a preset that starts with a jaw touching the tabletop."""

import mujoco as mj
import numpy as np
from scipy.optimize import LinearConstraint, least_squares, minimize

from ..reach.world import JAW_SIDE, MAX_JAW_OVERLAP_M, SLICES, samples
from .timing import CHECK_STEP

CLEARANCE_M = 0.01


def contacts(world, q):
    """Return all touching jaw geom IDs. Never exempt a different contact pair."""
    m, d = world.m, world.d
    d.qpos[world.ids] = q
    mj.mj_fwdPosition(m, d)
    jaws = set()
    for c in d.contact:
        if c.dist >= -1e-8 or world.ground in (c.geom1, c.geom2):
            continue
        a, b = c.geom1, c.geom2
        if world.names[b] == "desk":
            a, b = b, a
        if world.names[a] != "desk" or world.names[b] not in JAW_SIDE:
            raise ValueError(f"Preset collision: {world.names[a]} / {world.names[b]}")
        jaws.add(b)
    return jaws


def depth(world, geom, height):
    # The desk is a thin box. Its shortest separation can point down or sideways.
    # Measure the actual lowest jaw vertex relative to the top, not contact.dist.
    m, d = world.m, world.d
    k = m.geom_dataid[geom]
    if k < 0:
        raise ValueError("Unknown jaw mesh")
    i = m.mesh_vertadr[k]
    vertices = m.mesh_vert[i : i + m.mesh_vertnum[k]]
    z = vertices @ d.geom_xmat[geom].reshape(3, 3)[2] + d.geom_xpos[geom, 2]
    top = world.base.xpos[2] + height
    if z.max() < top or top - z.min() > MAX_JAW_OVERLAP_M + 1e-8:
        raise ValueError("Jaw outside tabletop recovery range")
    return top - z.min()


def check_lift(world, path, height):
    """Validate the entire exit, including the fresh start at send time."""
    previous = None
    for q in samples(path, CHECK_STEP):
        jaws = contacts(world, q)
        current = {g: depth(world, g, height) for g in jaws}
        if previous is None:
            origins = {g: world.d.geom_xpos[g, :2].copy() for g in jaws}
        else:
            for g, value in current.items():
                if g not in previous or value > previous[g] + 1e-8:
                    raise ValueError("Jaw entering desk during recovery")
                if np.linalg.norm(world.d.geom_xpos[g, :2] - origins[g]) > 0.002:
                    raise ValueError("Jaw moving sideways during recovery")
        previous = current
    if previous:
        raise ValueError("Jaw did not clear desk")


def _lift_arm(world, side, start, rise, count):
    arm = SLICES[side]
    wrist = world.d.body(f"wrist_roll_{side[0].upper()}_Link")
    origin, orientation = wrist.xpos.copy(), wrist.xmat.copy()
    bounds = world.lo[arm], world.hi[arm]
    prev = start[arm]

    def error(q):
        world.d.qpos[world.ids[arm]] = q
        mj.mj_kinematics(world.m, world.d)
        return np.r_[wrist.xpos - target, 0.1 * (wrist.xmat - orientation), 0.005 * (q - prev)]

    def cost(q):
        e = error(q)
        return e @ e

    for dz in np.linspace(0, rise, count + 1)[1:]:
        target = origin + [0, 0, dz]
        candidate = least_squares(error, np.clip(prev, *bounds), bounds=bounds, max_nfev=40).x
        limit = world.limits.wrist
        if limit is not None and np.abs(candidate[5:]).sum() > limit:
            # The box-constrained solution may spend more wrist travel than is
            # available. Redistribute the lift over all seven joints. The two
            # strips |J6 +/- J7| <= limit describe the full wrist diamond.
            axes = np.zeros((2, 7))
            axes[:, 5:] = ((1, 1), (1, -1))
            candidate = minimize(
                cost,
                candidate,
                method="SLSQP",
                bounds=list(zip(*bounds, strict=True)),
                constraints=LinearConstraint(axes, -limit, limit),
                options={"ftol": 1e-13, "maxiter": 100},
            ).x
        residual = error(candidate)
        if (
            not np.isfinite(residual).all()
            or np.linalg.norm(residual[:3]) > 0.002
            or np.linalg.norm(residual[3:12]) > 0.003
        ):
            raise ValueError("No vertical lift found")
        prev = candidate
        yield prev


def lift_path(world, start, height):
    """Raise only affected wrists, preserving orientation and the inactive arm."""
    jaws = contacts(world, start)
    if not jaws:
        return [start]
    rises = {}
    for g in jaws:
        side = JAW_SIDE[world.names[g]]
        rises[side] = max(rises.get(side, 0), depth(world, g, height) + CLEARANCE_M)

    # Bound the sideways arc of joint interpolation, especially near extension.
    count = int(np.ceil(max(rises.values()) / 0.02))
    path = np.tile(start, (count + 1, 1))
    for side, rise in rises.items():
        path[1:, SLICES[side]] = list(_lift_arm(world, side, start, rise, count))
    # An idle arm may already exceed the estimated profile. Leave it untouched
    # until the original preset planner handles the return from measured joints.
    for side in rises:
        wrist = world.limits.wrist
        if wrist is not None and np.any(np.abs(path[1:, SLICES[side]][:, 5:]).sum(axis=1) > wrist + 1e-12):
            raise ValueError("Lift outside wrist profile")
    check_lift(world, path, height)
    return list(path)
