"""Endpoint measurements for the full collision-free IK set at one target."""

from concurrent.futures import CancelledError
from threading import local

import mujoco as mj
import numpy as np

from ..reach.world import World

METRICS = {
    "D": "max Yoshikawa sqrt(det(J J^T)), m^3 (angular rows in radians)",
    "E": "max minimum joint margin, deg (incl. Euclidean distance to wrist coupling)",
    "F": "max active arm clearance, mm (capped at 30)",
    "G": "min sum of absolute joint differences from start, deg (endpoint only)",
    "H": "count of distinct collision-free IK solutions found",
}
state = local()


class Measure:
    def __init__(self, task):
        self.world = w = World(task)
        self.model = m = w.clearance_model()
        self.data = mj.MjData(m)
        self.data.qpos[:] = w.d.qpos
        self.dofs = np.array([w.m.jnt_dofadr[np.flatnonzero(w.m.jnt_qposadr == i)[0]] for i in w.ids])
        self.jac = np.empty((6, m.nv))
        active = np.zeros(m.nbody, bool)
        for i in range(1, m.nbody):
            active[i] = active[m.body_parentid[i]] or (
                m.body_jntnum[i] and m.jnt_dofadr[m.body_jntadr[i]] in self.dofs
            )
        self.active = active[m.geom_bodyid]
        self.wrist = w.wrist.id

    def one(self, q):
        w = self.world
        m, d = self.model, self.data
        q = np.asarray(q)
        d.qpos[w.ids] = q
        mj.mj_fwdPosition(m, d)
        tip = d.xpos[self.wrist] + d.xmat[self.wrist].reshape(3, 3) @ w.tip
        mj.mj_jac(m, d, self.jac[:3], self.jac[3:], tip, self.wrist)
        volume = float(np.prod(np.linalg.svd(self.jac[:, self.dofs], compute_uv=False)))
        margin = float(np.minimum(q - w.lo, w.hi - q).min())
        if w.task.wrist is not None:
            margin = min(margin, (w.task.wrist - abs(q[5:]).sum()) / np.sqrt(2))
        gap = 0.03
        for c in d.contact:
            if w.ground not in (c.geom1, c.geom2) and (self.active[c.geom1] or self.active[c.geom2]):
                gap = min(gap, c.dist)
        travel = np.sum(abs(q - w.task.start))
        return [
            volume,
            float(np.rad2deg(max(0, margin))),
            float(max(0, gap) * 1000),
            float(np.rad2deg(travel)),
        ]


def measure(task, solutions, cancel):
    if not solutions:
        return []
    if not hasattr(state, "probe") or state.probe.world.task != task:
        state.probe = Measure(task)
    rows = []
    for q in solutions:
        if cancel.is_set():
            raise CancelledError
        rows.append(state.probe.one(q))
    return rows


def aggregate(rows):
    if not rows:
        return None
    return [max(v) if i != 3 else min(v) for i, v in enumerate(zip(*rows))] + [len(rows)]
