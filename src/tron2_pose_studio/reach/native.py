"""Opt-in batch acceleration. Interactive solves always use the reference code."""

import ctypes as ct
import os
from functools import lru_cache

import mujoco as mj
import numpy as np

ptr, integer = ct.c_void_p, ct.c_int
vec = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
indices = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))


@lru_cache(1)
def library():
    path = os.getenv("TRON2_REACH_LIB")
    if not path:
        return None
    lib = ct.CDLL(path)
    if lib.scan_version() != mj.mj_version():
        raise RuntimeError("Rebuild the Reach kernels for this MuJoCo version")
    lib.scan_check.argtypes = [ptr, ptr, indices, integer, vec, integer, indices]
    lib.scan_fk.argtypes = [ptr, ptr, integer, integer, vec, integer, vec]
    lib.scan_ik.argtypes = [ptr, ptr, integer, integer, vec, vec, vec, integer, vec, indices]
    if hasattr(lib, "scan_coupled_ik"):
        lib.scan_coupled_ik.argtypes = [*lib.scan_ik.argtypes, ct.c_double]
        lib.scan_coupled_ik.restype = None
    lib.scan_endpoints.argtypes = [
        ptr,
        ptr,
        indices,
        integer,
        integer,
        integer,
        vec,
        vec,
        vec,
        vec,
        integer,
        integer,
        indices,
        indices,
    ]
    lib.scan_endpoints.restype = lib.scan_fk.restype = lib.scan_ik.restype = None
    return lib


class Kernel:
    def __init__(self, e):
        m, w = e.m, e.world
        first = int(e.ids[0])
        if not (
            m.nq == m.nv == m.njnt == 16
            and np.all(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
            and np.array_equal(e.ids, np.arange(first, first + 7))
            and w.m.nflex == 0
            and w.ids.shape == (7,)
        ):
            raise ValueError("Unsupported scan model")
        # Hold owners for as long as ctypes can see the raw pointers.
        self.model = m
        self.world_model = w.m
        self.world_data = w.d
        self.lib = library()
        self.wrist = e.task.wrist
        self.data = mj.MjData(m)
        self.args = m._address, self.data._address, first, e.site.id
        self.collision = w.m._address, w.d._address, np.ascontiguousarray(w.ids, np.int32), w.ground
        self.goal = np.ascontiguousarray(e.task.goal)
        self.pair = np.empty(2, np.int32)

    def fk(self, seeds):
        points = np.empty((len(seeds), 3))
        self.lib.scan_fk(*self.args, np.ascontiguousarray(seeds).reshape(len(seeds), 7), len(seeds), points)
        return points

    def refine(self, target, seeds):
        seeds = np.ascontiguousarray(seeds, dtype=float).reshape(-1, 7)
        out = np.empty_like(seeds)
        status = np.empty(len(seeds), np.int32)
        args = (
            *self.args,
            self.goal,
            np.ascontiguousarray(target).reshape(3),
            seeds,
            len(seeds),
            out,
            status,
        )
        if self.wrist is None:
            self.lib.scan_ik(*args)
        elif hasattr(self.lib, "scan_coupled_ik"):
            self.lib.scan_coupled_ik(*args, self.wrist)
        else:
            status.fill(-1)  # Old library: use the constrained Mink solver.
        return status, out

    def check(self, w, q):
        q = np.ascontiguousarray(q, dtype=float).reshape(-1, 7)
        if not w.within(q).all():
            w.failure = "limits"
            return False
        if self.lib.scan_check(*self.collision, q, len(q), self.pair):
            return True
        a, b = self.pair
        w.failure = f"{w.names[a]} / {w.names[b]}"
        return False

    def endpoints(self, w, xyz, rows, prior=0):
        if not len(rows):
            return
        q = np.ascontiguousarray(rows, dtype=float).reshape(-1, 7)
        if not w.within(q).all():
            raise ValueError("Unbounded scan seed")
        status = np.ones(len(q), np.int32)
        pairs = np.empty((len(q), 2), np.int32)
        self.lib.scan_endpoints(
            *self.collision,
            w.wrist.id,
            w.base.id,
            w.tip,
            self.goal,
            np.ascontiguousarray(xyz).reshape(3),
            q,
            prior,
            len(q),
            status,
            pairs,
        )
        for i in np.flatnonzero(status):
            ok = status[i] > 0
            if not ok:
                a, b = pairs[i]
                w.failure = f"{w.names[a]} / {w.names[b]}"
            yield q[i], ok
