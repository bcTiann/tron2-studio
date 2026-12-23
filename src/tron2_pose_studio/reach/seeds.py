"""Tron2 GUI reachability Sobol + shoulder branches, generalized to both arms.
See NOTICE.md. All angular inputs to the inner solver are radians.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from threading import Lock, local
from types import SimpleNamespace

import mink
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from ..ik import Tron2EndpointIK
from .native import Kernel
from .world import World


def rotate(axis, angles):
    return Rotation.from_rotvec(angles[:, None] * axis).as_matrix()


def shoulders(distal, goal, axes, lo, hi):
    frame = goal
    for j in reversed(range(3, 7)):
        frame = frame @ rotate(axes[j], -distal[:, j - 3])
    axis = axes[0]
    z = frame[:, :, 2]
    projection = z @ axis
    phase = np.arctan2(-axis[1], axis[2])
    beta = np.arccos(np.clip(projection, -1, 1))
    for q2 in (phase + beta, phase - beta):
        y = np.column_stack((np.zeros(len(z)), -np.sin(q2), np.cos(q2)))
        q1 = np.arctan2(np.cross(y, z) @ axis, (y * z).sum(1) - projection**2)
        rest = rotate(axes[1], -q2) @ rotate(axis, -q1) @ frame
        q3 = np.arctan2(rest[:, 1, 0], rest[:, 0, 0])
        first = (np.column_stack((q1, q2, q3)) - lo[:3]) % (2 * np.pi) + lo[:3]
        valid = (first <= hi[:3]).all(axis=1)
        yield np.flatnonzero(valid), np.column_stack((first[valid], distal[valid]))


class WristLimit:
    """Four linear faces of |pitch| + |roll| <= budget in the displacement QP."""

    def __init__(self, nv, indices, budget):
        self.G = np.zeros((4, nv))
        self.G[:, indices] = [[1, 1], [1, -1], [-1, 1], [-1, -1]]
        self.budget = budget

    def compute_qp_inequalities(self, configuration, dt):
        return mink.Constraint(G=self.G, h=self.budget - self.G @ configuration.q)


class Solver:
    def __init__(self, task):
        self.task = task
        self.world = World(task)
        cal = SimpleNamespace(base_link="base_Link", provenance={"urdf": {"path": task.scene.urdf}})
        ik = Tron2EndpointIK(cal)
        m = self.m = ik._model
        joint = np.array([m.joint(n).id for n in ik._names[task.side]])
        self.ids = m.jnt_qposadr[joint]
        self.dofs = m.jnt_dofadr[joint]
        self.axes = m.jnt_axis[joint]
        self.lo, self.hi = task.bounds
        m.jnt_range[joint] = task.bounds.T
        self.site = m.site("sdk_tcp_" + task.side)
        self.cfg = mink.Configuration(m)
        self.frame = mink.FrameTask(
            self.site.name, "site", position_cost=1.0, orientation_cost=0.215, lm_damping=0.001
        )
        self.posture = mink.PostureTask(m, cost=0.001)
        m.jnt_limited[:] = 0
        m.jnt_limited[joint] = 1
        self.limits = [mink.ConfigurationLimit(m, gain=1.0)]
        if task.wrist is not None:
            self.limits.append(WristLimit(m.nv, m.jnt_dofadr[joint[-2:]], task.wrist))
        self.freeze = [ik._freeze[task.side]]
        self.work = m.qpos0.copy()
        # Triangle inequality on consecutive points on the joint axes.
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        offsets = np.array([0.07609, 0.032, 0.1374, -0.02972, 0, -0.0367, -0.0317])
        if task.side == "right":
            offsets[[0, 3, 5]] *= -1
        pts = d.xanchor[joint] + offsets[:, None] * d.xaxis[joint]
        self.origin = pts[0]
        end = self.site.id
        tip = d.site_xmat[end].reshape(3, 3).T @ (pts[-1] - d.site_xpos[end])
        self.delta = task.goal @ tip - task.shift
        self.radius = (
            np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            + 0.00021
            + np.linalg.norm(tip) * np.deg2rad(0.02)
        )
        self.tree = None
        self.kernel = None

    def accelerate(self):
        self.initial = self.world.valid(self.task.start), self.world.failure
        self.kernel = self.world.kernel = Kernel(self)
        with bank_lock:
            if self.task not in state.banks:
                self.bank()
                state.banks[self.task] = (self.tree, self.groups, self.q, self.mate)
            self.tree, self.groups, self.q, self.mate = state.banks[self.task]

    def inside(self, xyz):
        return np.linalg.norm(xyz + self.delta - self.origin) <= self.radius

    def bank(self):
        dist = qmc.Sobol(4, scramble=True, seed=782).random_base2(self.task.power)
        dist = dist * (self.hi - self.lo)[3:] + self.lo[3:]

        if self.task.wrist is not None:
            # Sample only feasible intervals, retaining the full Sobol count.
            lo, hi = self.lo[5:], self.hi[5:]
            u = (dist[:, 2:] - lo) / (hi - lo)
            span = self.task.wrist - abs(np.clip(0.0, lo[1], hi[1]))
            a, b = max(-span, lo[0]), min(span, hi[0])
            dist[:, 2] = a + u[:, 0] * (b - a)
            span = self.task.wrist - abs(dist[:, 2])
            a, b = np.maximum(-span, lo[1]), np.minimum(span, hi[1])
            dist[:, 3] = a + u[:, 1] * (b - a)

        def branch(i):
            return [
                (ids + i, q)
                for ids, q in shoulders(dist[i : i + 16384], self.task.goal, self.axes, self.lo, self.hi)
            ]

        blocks = range(0, len(dist), 16384)
        if self.kernel and len(blocks) > 1:
            # map preserves the Sobol and shoulder branch order.
            with ThreadPoolExecutor(4) as pool:
                parts = [pair for block in pool.map(branch, blocks) for pair in block]
        else:
            parts = [pair for i in blocks for pair in branch(i)]
        self.groups = np.concatenate([a for a, _ in parts])
        self.q = np.vstack([q for _, q in parts])
        self.mate = np.full(len(self.groups), -1, dtype=int)
        order = np.argsort(self.groups)
        a = np.flatnonzero(np.diff(self.groups[order]) == 0)
        self.mate[order[a]] = order[a + 1]
        self.mate[order[a + 1]] = order[a]
        if self.kernel:
            points = self.kernel.fk(self.q)
        else:
            d = mj.MjData(self.m)
            points = np.empty((len(self.q), 3))
            for j, q in enumerate(self.q):
                d.qpos[self.ids] = q
                mj.mj_kinematics(self.m, d)
                points[j] = d.site_xpos[self.site.id]
        self.tree = cKDTree(points + self.task.shift)

    def seeds(self, xyz):
        if self.tree is None:
            self.bank()
        if not len(self.q):
            return
        _, idx = self.tree.query(xyz, k=list(range(1, min(64, len(self.q)) + 1)))
        used = set()
        for j in idx:
            group = self.groups[j]
            if group in used:
                continue
            used.add(group)
            yield self.q[j]
            if self.mate[j] >= 0:
                yield self.q[self.mate[j]]
            if len(used) == 32:
                break

    def refine(self, xyz, seed):
        target = xyz - self.task.shift
        goal = self.task.goal
        self.frame.set_target(
            mink.SE3.from_rotation_and_translation(
                mink.SO3(Rotation.from_matrix(goal).as_quat(scalar_first=True)), target
            )
        )
        self.work[self.ids] = seed
        self.cfg.update(self.work)
        self.posture.set_target(self.work.copy())
        d = self.cfg.data
        for i in range(33):
            if np.linalg.norm(d.site_xpos[self.site.id] - target) <= 0.0001 and np.trace(
                d.site_xmat[self.site.id].reshape(3, 3).T @ goal
            ) >= 1 + 2 * np.cos(np.deg2rad(0.02)):
                q = self.work[self.ids].copy()
                if self.world.endpoint(q, xyz):
                    return q
                return None
            if i == 32:
                return None
            try:
                v = mink.solve_ik(
                    self.cfg,
                    [self.frame, self.posture],
                    1.0,
                    solver="daqp",
                    limits=self.limits,
                    constraints=self.freeze,
                    damping=1e-7,
                )
            except mink.NoSolutionFound:
                return None
            nq = np.clip(self.cfg.integrate(v, 1.0)[self.ids], self.lo, self.hi)
            if not np.isfinite(nq).all() or np.max(np.abs(nq - self.work[self.ids])) < 1e-8:
                return None
            self.work[self.ids] = nq
            self.cfg.update(self.work)

    def checked(self, xyz, prior):
        """Yield the same ordered (solution, contact-free) pairs as the scalar solver."""
        if self.kernel is None:
            for q in self.candidates(xyz, prior):
                yield q, self.world.valid(q)
            return
        seeds = self.seeds(xyz)
        target = xyz - self.task.shift
        unique = []
        if prior:
            rows = np.asarray(prior)
            rows = rows[self.world.within(rows)]
            for q, ok in self.kernel.endpoints(self.world, xyz, rows, len(rows)):
                unique.append(q)
                yield q, ok
        size = 1
        while chunk := list(islice(seeds, size)):
            status, out = self.kernel.refine(target, chunk)
            if (status < 0).any():
                for i in np.flatnonzero(status < 0):
                    alt = self.refine(xyz, chunk[i])
                    if alt is not None:
                        out[i] = alt
                        status[i] = 1
            good = out[status == 1]
            good = good[self.world.within(good)]
            if len(good):
                n = len(unique)
                rows = np.vstack([*unique, good]) if n else good
                for i, pair in enumerate(self.kernel.endpoints(self.world, xyz, rows, n)):
                    if i >= n:
                        unique.append(pair[0])
                        yield pair
            size = 64

    def candidates(self, xyz, prior=()):
        unique = []
        for q in prior:
            q = np.asarray(q)
            if ((self.lo <= q) & (q <= self.hi)).all() and self.world.endpoint(q, xyz):
                unique.append(q)
                yield q
        for seed in self.seeds(xyz):
            q = self.refine(xyz, seed)
            if q is not None and not any(np.max(abs(q - r)) <= np.deg2rad(0.5) for r in unique):
                unique.append(q)
                yield q


# Each worker owns its Mink and MuJoCo scratch. A batch shares only read-only banks.
state = local()
bank_lock = Lock()


def init_worker(banks):
    state.banks = banks


def _solver(task):
    e = Solver(task)
    if hasattr(state, "banks"):
        e.accelerate()
    return e


def solver(task):
    if not hasattr(state, "lookup"):
        state.lookup = lru_cache(2)(_solver)
    return state.lookup(task)
