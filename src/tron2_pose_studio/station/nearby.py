"""Local alternatives in table coordinates. Never change the requested target during search."""

from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np

from ..reach.native import library
from ..reach.planning import evaluate
from ..reach.seeds import init_worker, solver
from .target import turn

FAILURES = ("no_ik", "bound", "endpoint_collision", "timeout", "review_failed")


def probes(task, cm):
    # Keep a single axis per proposal so the user knows what changed.
    for step in (1, 2, 3, 5, 8, 10):
        for axis in (2, 0, 1):
            for sign in (1, -1):
                point = list(cm)
                point[axis] += sign * step
                yield axis, sign * step, task, tuple(point)
    for step in (5, 10, 15):
        for axis in range(3):
            for sign in (1, -1):
                pyr = list(task.pyr)
                pyr[axis] += sign * step
                yield axis + 3, sign * step, replace(task, pyr=tuple(pyr)), cm


def search_nearby(task, cm, cancel):
    native = library()
    seen = {}
    for axis, delta, choice, point in probes(task, cm):
        if cancel.is_set():
            raise CancelledError
        if axis in seen and seen[axis]["direct"]:
            continue
        # A first witness suffices for B. If it can't connect, search the other branches.
        if native:
            init_worker({})
        r = evaluate(choice, point, preview=True, cancel=cancel)
        if not r["B"]:
            continue
        w = solver(choice).world

        def connects(q, w=w, choice=choice, point=point):
            return w.endpoint(q, choice.target(point)) and w.check([choice.start, q], 0.005)

        direct = connects(r["free"][0])
        if not direct:
            r = evaluate(choice, point, preview=True, single=True, cancel=cancel)
            for q in r["free"]:
                if cancel.is_set():
                    raise CancelledError
                if connects(q):
                    direct = True
                    break
        if axis not in seen or direct:
            seen[axis] = {"axis": axis, "delta": delta, "cm": point, "pyr": choice.pyr, "direct": direct}
        if len(seen) == 6 and all(x["direct"] for x in seen.values()):
            break
    return sorted(
        seen.values(),
        key=lambda x: (not x["direct"], abs(x["delta"]) / (5 if x["axis"] >= 3 else 1), x["axis"]),
    )


def move_grasp(t, row):
    # Keep the requested grasp point fixed even if the editor currently pivots around TCP.
    tool = turn(row["pyr"])
    grasp = np.array(row["cm"]) * 0.01 + [0, 0, t.height]
    point = grasp if t.pivot == "grasp" else grasp - tool.apply([t.offset / 1000, 0, 0])
    t.drag(point, tool)
