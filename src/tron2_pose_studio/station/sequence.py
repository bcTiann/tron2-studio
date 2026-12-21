"""Pose-only task recipes. Recompute every transition against the active scene."""

from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from threading import Event

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from ..reach.planning import at_time, evaluate, playback, search
from ..reach.world import SLICES, Task, World

DIM = {"joint": 7, "free": 6, "linear": 6, "gripper": 1, "head": 2, "wait": 1}
MAX_STEPS = 64


@dataclass(frozen=True)
class Step:
    kind: str
    side: str
    values: tuple
    offset: float = 42

    def __post_init__(self):
        if self.side not in SLICES or self.kind not in DIM or len(self.values) != DIM[self.kind]:
            raise ValueError("Invalid step")
        if not all(
            type(x) in (float, int, np.float64) and -1000 <= x <= 1000 for x in (*self.values, self.offset)
        ):
            raise ValueError("Invalid parameters")
        if self.kind == "wait" and not 0.1 <= self.values[0] <= 600:
            raise ValueError("Invalid wait")
        if self.kind == "gripper" and not 0 <= self.values[0] <= 100:
            raise ValueError("Invalid opening")


@dataclass
class Clip:
    coords: np.ndarray
    times: np.ndarray
    method: str

    @property
    def length(self):
        return float(self.times[-1])

    def sample(self, t):
        return at_time(self.coords, self.times, t)


class Blocked(Exception):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise CancelledError


def check_scene(task):
    if not task.limits.accepts(task.scene.start):
        raise Blocked("limits")
    w = World(task)
    if not w.valid(task.start):
        raise Blocked("collision")


def full_pose(scene):
    return np.array((*scene.start, *scene.openings), dtype=float)


def with_pose(scene, vec):
    return replace(scene, start=tuple(vec[:16]), openings=tuple(vec[16:]))


def linear_path(task, goal, cancel):
    """Track the grasp point, interpolating orientation on the shortest SO(3) arc."""
    w = World(task)
    start, rot = w.fk(task.start)
    orient = Slerp([0, 1], Rotation.from_matrix([rot, task.goal]))
    angle = (orient(1.0) * orient(0.0).inv()).magnitude()
    distance = np.linalg.norm(goal - start)
    if distance > 2:
        raise Blocked("linear")
    n = max(1, int(np.ceil(max(distance / 0.004, angle / np.deg2rad(1.5)))))
    path = [task.start]
    for i in range(1, n + 1):
        check_cancel(cancel)
        u = i / n
        xyz = start + (goal - start) * u
        r = orient(u)
        prev = path[-1]

        def error(q, r=r, xyz=xyz, prev=prev):
            pos, mat = w.fk(q)
            delta = (r.inv() * Rotation.from_matrix(mat)).as_rotvec()
            excess = max(0, abs(q[5]) + abs(q[6]) - task.wrist) if task.wrist else 0
            return np.r_[pos - xyz, 0.25 * delta, 0.001 * (q - prev), 10 * excess]

        q = least_squares(error, prev, bounds=(w.lo, w.hi), max_nfev=30).x
        if np.max(abs(q - prev)) > 0.15:
            raise Blocked("linear")
        for a in (0.25, 0.5, 0.75, 1.0):
            p, m = w.fk(prev + a * (q - prev))
            f = (i - 1 + a) / n
            if np.linalg.norm(p - start - (goal - start) * f) > 0.0002 or (
                orient(f).inv() * Rotation.from_matrix(m)
            ).magnitude() > np.deg2rad(0.02):
                raise Blocked("linear")
        path.append(q)
    return path


def segment(base, step, cancel):
    check_cancel(cancel)
    task = replace(base, side=step.side, offset=step.offset)
    scene = task.scene
    initial = full_pose(scene)
    check_scene(task)
    method = step.kind
    vals = step.values
    if method in ("wait", "gripper", "head"):
        end = initial.copy()
        if method == "wait":
            seconds = vals[0]
        elif method == "gripper":
            end[16 + int(task.side == "right")] = vals[0]
            seconds = max(0.3, np.max(abs(end - initial)) / 40)
        else:
            end[14:16] = vals
            if not task.limits.accepts(end[:16]):
                raise Blocked("limits")
            seconds = max(0.5, float(playback([initial, end])[1][-1]))
        n = max(
            1, int(np.ceil(max(max(abs(end[:16] - initial[:16])) / 0.01, max(abs(end[16:] - initial[16:])))))
        )
        for p in np.linspace(initial, end, n + 1)[1:]:
            check_cancel(cancel)
            check_scene(replace(task, scene=with_pose(scene, p)))
        return Clip(np.array([initial, end]), np.array([0.0, seconds]), method)
    if method == "joint":
        if not World(task).within(vals):
            raise Blocked("limits")
        path = [task.start, np.asarray(vals)]
        method = "C1"
    else:
        task = replace(task, pyr=vals[3:])
        goal = task.target(vals[:3])
        if method == "free":
            result = evaluate(task, vals[:3], single=True, cancel=cancel)
            if not result["C"]:
                raise Blocked(result["status"])
            candidate = result["paths"][0]
            method, path = candidate["kind"], candidate["path"]
        else:
            path = linear_path(task, goal, cancel)
        if not World(task).endpoint(path[-1], goal):
            raise Blocked("review_failed")
    w = World(task)
    if not np.allclose(path[0], task.start, atol=1e-9, rtol=0) or not w.check(path, 0.01):
        raise Blocked("limits" if w.failure == "limits" else "collision")
    q, times = playback(path)
    coords = np.tile(initial, (len(q), 1))
    coords[:, SLICES[task.side]] = q
    return Clip(coords, times, method)


def exact(task, cm, q, plan, cancel):
    """Plan to the exact arm posture selected in Teach, without switching IK branch."""
    w = World(task)
    q = np.asarray(q)
    ok = w.endpoint(q, task.target(cm)) and w.valid(q)
    r = {
        "solutions": [q.tolist()],
        "free": [q.tolist()] if ok else [],
        "paths": [],
        "A": True,
        "B": ok,
        "C": False,
        "status": "preview" if ok else "endpoint_collision",
        "contact": w.failure,
    }
    if not ok:
        return r
    if not w.valid(task.start):
        return dict(r, status="invalid_start", contact=w.failure)
    if not plan:
        return r
    if w.check([task.start, q], 0.01):
        paths = [(np.array([task.start, q]), "C1")]
    else:
        from ..reach.planning import BUDGETS

        paths, _, _, r["status"] = search(w, np.array([q]), BUDGETS, single=True, cancel=cancel)
    for path, kind in paths:
        if np.allclose(path[-1], q, atol=1e-8, rtol=0) and w.check(path, 0.01):
            r["paths"].append({"path": np.asarray(path).tolist(), "kind": kind})
    if r["paths"]:
        r.update(C=True, status="ok")
    elif r["status"] == "ok":
        r["status"] = "review_failed"
    return r


def demo():
    from ..reach.world import READY

    def target(kind, height):
        return Step(kind, "left", (40, 10, height, 45, 0, 0))

    return [
        target("free", 6.5),
        target("linear", 3.5),
        Step("gripper", "left", (15,)),
        Step("wait", "left", (0.6,)),
        target("linear", 6.5),
        Step("gripper", "left", (50,)),
        Step("joint", "left", READY[:7]),
    ]


def build(base, steps, prior, cancel):
    clips = list(prior)
    try:
        for step in steps[len(clips) :]:
            if clips:
                base = replace(base, scene=with_pose(base.scene, clips[-1].coords[-1]))
            clips.append(segment(base, step, cancel))
    except Blocked as exc:
        return clips, str(exc)
    return clips, ""


class Program:
    def __init__(self):
        self.steps = []
        self.clips = []
        self.cancel = Event()
        self.pending = False
        self.playing = False
        self.preview = False
        self.time = 0.0
        self.error = ""
        self.base = None
        self.revision = 0

    def edit(self, op, i, value=None):
        n = len(self.steps)
        if type(i) != int or not 0 <= i < n + int(op == "insert"):
            raise ValueError
        if op in ("insert", "copy") and n >= MAX_STEPS:
            raise ValueError
        if op == "insert":
            self.steps.insert(i, value)
        elif op == "replace":
            self.steps[i] = value
        elif op == "copy":
            self.steps.insert(i + 1, self.steps[i])
            i += 1
        elif op == "delete":
            self.steps.pop(i)
        elif op == "move" and type(value) == int and 0 <= value < n:
            self.steps.insert(value, self.steps.pop(i))
            i = min(i, value)
        else:
            raise ValueError
        self.invalidate(i)

    def reset(self, task):
        base = Task(task.scene, limits=task.limits)
        if self.base != base:
            self.base = base
            self.invalidate(0)

    def invalidate(self, i):
        self.cancel.set()
        self.revision += 1
        del self.clips[i:]
        self.preview = self.pending = self.playing = False
        self.time = 0.0
        self.error = ""

    def plan(self, pool, post):
        if not self.steps or self.pending:
            return
        self.invalidate(0 if len(self.clips) == len(self.steps) else len(self.clips))
        self.pending = True
        self.cancel = Event()
        rev = self.revision
        job = pool.submit(build, self.base, tuple(self.steps), tuple(self.clips), self.cancel)
        job.add_done_callback(lambda f: post("compiled", (rev, f)))

    def finish(self, revision, job):
        if revision == self.revision:
            self.pending = False
            try:
                self.clips, self.error = job.result()
            except Exception:
                self.error = "failed"
                raise

    @property
    def length(self):
        return sum(c.length for c in self.clips)

    def locate(self):
        t = self.time
        for i, c in enumerate(self.clips):
            if t <= c.length + 1e-9 or i == len(self.clips) - 1:
                return i, c.sample(float(np.clip(t, 0, c.length)))
            t -= c.length
        raise ValueError

    def state(self):
        return {
            "steps": [vars(step) for step in self.steps],
            "clips": [[c.method, c.length] for c in self.clips],
            "time": self.time,
            "length": self.length,
            "pending": self.pending,
            "playing": self.playing,
            "error": self.error,
            "revision": self.revision,
            "current": self.locate()[0] if self.preview else -1,
        }
