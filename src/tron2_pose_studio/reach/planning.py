"""Geometric plans, never controller commands. Angles in rad, distances in m."""

from concurrent.futures import CancelledError
from dataclasses import replace
from time import monotonic

import numpy as np
from ompl import base as ob
from ompl import geometric as og

from .recovery import recover
from .seeds import solver

BUDGETS = (1.0, 5.0, 15.0)


def qarray(state, n=7):
    return np.fromiter((state[i] for i in range(n)), float, n)


def project_tree(si, planner, world):
    graph = ob.PlannerData(si)
    planner.getPlannerData(graph)
    n = min(2500, graph.numVertices())
    points = [world.fk(qarray(graph.getVertex(i).getState()))[0].tolist() for i in range(n)]
    return [[points[i], points[j]] for i in range(n) for j in graph.getEdges(i) if j < n]


def search(world, goals, budgets, *, single=False, replay=None, cancel=None):
    n = len(world.lo)
    space = ob.RealVectorStateSpace(n)
    bounds = ob.RealVectorBounds(n)
    for i, (lo, hi) in enumerate(zip(world.lo, world.hi)):
        bounds.setLow(i, lo)
        bounds.setHigh(i, hi)
    space.setBounds(bounds)
    si = ob.SpaceInformation(space)

    def state(q):
        s = space.allocState()
        for i, v in enumerate(q):
            s[i] = float(v)
        return s

    si.setStateValidityChecker(lambda s: world.valid(qarray(s, n)))
    si.setStateValidityCheckingResolution(0.02 / space.getMaximumExtent())
    si.setup()
    p = ob.ProblemDefinition(si)
    p.addStartState(state(world.task.start))
    group = ob.GoalStates(si)
    for q in goals:
        group.addState(state(q))
    p.setGoal(group)
    planner = og.RRTConnect(si)
    planner.setRange(0.42)
    planner.setProblemDefinition(p)
    planner.setup()
    paths = []
    tree = []
    used = []
    status = "timeout"

    def accept(path):
        arr = np.array([qarray(s, n) for s in path.getStates()])
        if len(arr) < 2 or not np.allclose(arr[0], world.task.start, atol=1e-8, rtol=0):
            return
        if not any(np.linalg.norm(arr[-1] - q) < 1e-7 for q in goals):
            return
        if not world.check(arr, 0.01):
            return
        simp = og.PathSimplifier(si)
        simp.partialShortcutPath(path, 32)
        simp.reduceVertices(path, 24)
        simp.smoothBSpline(path, 2)
        smooth = np.array([qarray(s, n) for s in path.getStates()])
        if not np.allclose(smooth[[0, -1]], arr[[0, -1]], atol=1e-8, rtol=0):
            return
        if not world.check(smooth, 0.01):
            # Retry on the original verified path with conservative corner rounding.
            safe = og.PathGeometric(si)
            for q in arr:
                safe.append(state(q))
            simp.reduceVertices(safe, 16)
            simp.smoothBSpline(safe, 1)
            smooth = np.array([qarray(s, n) for s in safe.getStates()])
            if not np.allclose(smooth[[0, -1]], arr[[0, -1]], atol=1e-8, rtol=0) or not world.check(
                smooth, 0.01
            ):
                return
        paths.append((smooth, "C2"))

    if replay is not None:
        raw = og.PathGeometric(si)
        for q in replay:
            raw.append(state(q))
        if (
            len(replay) >= 2
            and np.allclose(replay[0], world.task.start, atol=1e-8, rtol=0)
            and any(np.linalg.norm(np.subtract(replay[-1], q)) < 1e-7 for q in goals)
            and world.check(replay, 0.01)
        ):
            paths.append((np.array(replay), "C2"))
    for budget in budgets:
        if paths and not single:
            break
        if paths:
            budget = min(budget, 1.0)
        used.append(budget)
        if cancel is None:
            planner.solve(float(budget))
        else:
            deadline = monotonic() + budget
            condition = ob.PlannerTerminationCondition(
                lambda end=deadline: cancel.is_set() or monotonic() >= end
            )
            planner.solve(condition)
            if cancel.is_set():
                raise CancelledError
        if single:
            tree.extend(project_tree(si, planner, world))
        if p.hasExactSolution():
            before = len(paths)
            accept(p.getSolutionPath())
            if len(paths) == before:
                status = "review_failed"
            if paths and not single:
                break
            # Independent alternatives for interactive ranking only.
            planner.clear()
        p.clearSolutionPaths()
    return paths, tree[:3000], used, "ok" if paths else status


def candidate(path, kind):
    q = np.asarray(path)
    travel = np.sum(np.abs(np.diff(q, axis=0)), axis=0)
    return {"kind": kind, "path": q.tolist(), "peak": float(np.max(travel)), "total": float(sum(travel))}


def rank(world, choices):
    # A clearance tie-break only among near-equal paths. Limit detailed clearance
    # queries to relevant candidates and report the measurement cap explicitly.
    choices.sort(key=lambda x: (x["peak"], x["total"]))
    finalists = []
    for c in choices:
        if not any(
            np.max(abs(np.subtract(c["path"][-1], a["path"][-1]))) < np.deg2rad(0.5)
            and abs(c["total"] - a["total"]) < 0.01
            for a in finalists
        ):
            finalists.append(c)
        if len(finalists) == 5:
            break
    for c in finalists:
        c["gap"] = world.clearance(c["path"])
    return sorted(
        finalists, key=lambda x: (round(np.rad2deg(x["peak"])), round(np.rad2deg(x["total"])), -x["gap"])
    )[:3]


def empty_result():
    return {
        "A": False,
        "B": False,
        "C": False,
        "status": "bound",
        "solutions": [],
        "free": [],
        "paths": [],
        "tree": [],
        "budgets": [],
        "source": "search",
    }


def evaluate(task, cm, *, single=False, preview=False, budgets=BUDGETS, prior=None, cached=None, cancel=None):
    if cancel is not None and cancel.is_set():
        raise CancelledError
    e = solver(task)
    w = e.world
    xyz = task.target(cm)
    result = empty_result()
    if not e.inside(xyz):
        return result
    start = task.start
    if e.kernel:
        start_ok, issue = e.initial
    else:
        start_ok = w.valid(start)
        issue = w.failure
    if prior and prior["C"] and not single:
        path = np.asarray(prior["paths"][0]["path"])
        if w.endpoint(path[-1], xyz) and w.check(path, 0.01):
            return dict(
                result,
                A=True,
                B=True,
                C=True,
                solutions=[path[-1].tolist()],
                free=[path[-1].tolist()],
                paths=[candidate(path, prior["paths"][0]["kind"])],
                status="ok",
                source="shared",
            )
    seeds = []
    if cached:
        seeds.extend(cached["solutions"])
    if prior:
        seeds.extend(prior["solutions"])
    if single:
        seeds.append(start)
    choices = []
    seen = set()

    def endpoints():
        yield from e.checked(xyz, seeds)
        if single and not result["B"]:
            for q, ok in recover(e, xyz, cancel):
                if ok:
                    result["source"] = "slsqp"
                    result.pop("contact", None)
                yield q, ok

    for q, ok in endpoints():
        if cancel is not None and cancel.is_set():
            raise CancelledError
        if tuple(q) in seen:
            continue
        seen.add(tuple(q))
        result["solutions"].append(q.tolist())
        result["A"] = True
        if not ok:
            result["contact"] = w.failure
            continue
        result["B"] = True
        result["free"].append(q.tolist())
        if preview or not start_ok:
            if not single:
                break
            continue
        if w.check([start, q], 0.01):
            choices.append(candidate([start, q], "C1"))
            if not single:
                break
    if not result["B"]:
        result["status"] = "endpoint_collision" if result["A"] else "no_ik"
        return result
    if not start_ok:
        result.update(status="invalid_start", contact=issue)
        return result
    if preview:
        result["status"] = "preview"
        return result
    if not choices:
        raw = None
        if cached and cached["C"] and cached["paths"][0]["kind"].startswith("C2"):
            raw = cached["paths"][0]["path"]
        paths, tree, used, status = search(
            w, np.array(result["free"]), budgets, single=single, replay=raw, cancel=cancel
        )
        result.update(tree=tree, budgets=used, status=status)
        choices = [candidate(q, k) for q, k in paths]
    if choices:
        result.update(C=True, status="ok", paths=rank(w, choices) if single else choices)
    return result


def compare(task, cm, **kwargs):
    """Narrow first. Check every inherited witness under the recipient's limits."""
    if task.limits is not None:
        # Profiles need not nest (J2 and wrist coupling). Validate every witness.
        old = evaluate(replace(task, limits=None, j7=43.0), cm, **kwargs)
        return [old, evaluate(task, cm, prior=old, **kwargs)]
    oem = replace(task, j7=43.0)
    if task.j7 == 43:
        r = evaluate(oem, cm, **kwargs)
        return [r, dict(r, source="shared")]
    first, second = (oem, task) if task.j7 > 43 else (task, oem)
    a = evaluate(first, cm, **kwargs)
    # Both evaluations use the identical frozen scene and arm. For the freshly
    # checked path only, inclusion of the joint boxes proves validity in both.
    if a["C"] and not kwargs.get("single") and solver(first).kernel:
        lo, hi = first.bounds
        low, high = second.bounds
        if np.all(low <= lo) and np.all(hi <= high):
            path = a["paths"][0]
            b = dict(
                empty_result(),
                A=True,
                B=True,
                C=True,
                status="ok",
                source="shared",
                solutions=a["solutions"].copy(),
                free=a["free"].copy(),
                paths=[path],
            )
            return [a, b] if task.j7 > 43 else [b, a]
    b = evaluate(second, cm, prior=a, **kwargs)
    if not a["C"] and b["A"]:
        # Do not let finite IK sampling invent a gain if a verified witness fits both.
        w = solver(first).world
        for q in map(np.asarray, b["solutions"]):
            if ((q >= w.lo) & (q <= w.hi)).all() and w.endpoint(q, first.target(cm)):
                if not a["A"]:
                    a.update(A=True, status="endpoint_collision", source="shared", solutions=[q.tolist()])
                if not a["B"] and w.valid(q):
                    a = evaluate(first, cm, prior=b, **kwargs)
                    a["source"] = "shared"
                    break
        if b["C"] and not a["C"] and w.check(b["paths"][0]["path"], 0.01):
            a.update(C=True, B=True, A=True, status="ok", source="shared", paths=b["paths"][:1])
    return [a, b] if task.j7 > 43 else [b, a]


def playback(path):
    """Rest-to-rest cubic joint interpolation along each checked segment, for display."""
    q = np.array(path, dtype=float)
    amplitude = np.abs(np.diff(q, axis=0)).max(axis=1)
    dt = np.maximum(0.025, np.maximum(1.5 * amplitude / 1.2, np.sqrt(6 * amplitude / 3.0)))
    return q, np.r_[0, np.cumsum(dt)]


def at_time(q, times, t):
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    u = np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1)
    return q[i] + (q[i + 1] - q[i]) * u * u * (3 - 2 * u)
