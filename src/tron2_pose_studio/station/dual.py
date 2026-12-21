"""Synchronous bimanual goal pairs. No hardware command path."""

from concurrent.futures import CancelledError
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np

from ..client import PROTOCOL_JOINT_NAMES
from ..reach.native import library
from ..reach.planning import BUDGETS, candidate, empty_result, evaluate, search
from ..reach.seeds import init_worker
from ..reach.world import World


class PairWorld(World):
    def __init__(self, task, *, include_table=True):
        super().__init__(replace(task, sim_single_arm=False), include_table=include_table)
        self.limits = task.limits
        self.task = SimpleNamespace(start=np.array(task.scene.start[:14]))
        self.ids = np.array([self.m.joint(n).qposadr[0] for n in PROTOCOL_JOINT_NAMES[:14]])
        self.lo, self.hi = np.array([self.limits.lower[:14], self.limits.upper[:14]])

    def within(self, q):
        q = np.asarray(q)
        ok = ((q >= self.lo) & (q <= self.hi)).all(axis=-1)
        if self.limits.wrist is not None:
            for i in (5, 12):
                ok &= np.abs(q[..., i : i + 2]).sum(axis=-1) <= self.limits.wrist + 1e-12
        return ok


def solve_pair(tasks, plan, cancel, pins=(None, None)):
    if library():
        init_worker({})
    result = empty_result()
    candidates = []
    for (task, cm), pin in zip(tasks, pins, strict=True):
        # A partner arm may move out of the way. Do not discard solutions
        # colliding with the partner at its initial pose.
        if pin is None:
            rows = evaluate(task, cm, preview=True, single=True, cancel=cancel)["solutions"]
        else:
            rows = [pin.tolist()] if World(task).endpoint(pin, task.target(cm)) else []
        if not rows:
            result.update(missing=task.side)
            return result
        candidates.append(rows)
    w = PairWorld(tasks[0][0])
    start = w.task.start
    goals = np.asarray([l + r for l, r in product(*candidates)])
    diff = np.abs(goals - start)
    goals = goals[np.lexsort((diff.sum(axis=1), diff.max(axis=1)))]
    result.update(A=True, solutions=goals.tolist())
    for q in goals:
        if cancel.is_set():
            raise CancelledError
        if w.valid(q):
            result["free"].append(q.tolist())
        else:
            result["contact"] = w.failure
    free = result["free"]
    if not free:
        return dict(result, status="endpoint_collision")
    result.update(B=True, status="preview")
    if not w.valid(start):
        return dict(result, status="invalid_start", contact=w.failure)
    if not plan:
        return result
    choices = []
    for q in free:
        if cancel.is_set():
            raise CancelledError
        if w.check([start, q], 0.01):
            choices = [candidate([start, q], "C1")]
            break
    if not choices:
        paths, _, _, status = search(w, np.asarray(free), BUDGETS, cancel=cancel)
        result["status"] = status
        choices = [candidate(path, kind) for path, kind in paths]
    for c in choices:
        end = c["path"][-1]
        if any(
            pin is not None and not np.allclose(end[7 * i : 7 * i + 7], pin, atol=1e-8, rtol=0)
            for i, pin in enumerate(pins)
        ):
            result["status"] = "review_failed"
            continue
        if w.check(c["path"], 0.005) and all(
            World(t).endpoint(end[7 * i : 7 * i + 7], t.target(cm)) for i, (t, cm) in enumerate(tasks)
        ):
            free.sort(key=lambda q: np.linalg.norm(np.subtract(q, end)))
            return dict(result, C=True, paths=[c], status="ok")
        result["status"] = "review_failed"
    return result


def pair_tasks(task, cm, other):
    point, pyr = other.goal()
    partner = replace(task, side="right" if task.side == "left" else "left", pyr=pyr, offset=other.offset)
    arms = [(task, cm), (partner, point)]
    return arms if task.side == "left" else arms[::-1]
