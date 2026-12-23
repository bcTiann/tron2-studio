"""Progressive sampling on one immutable scene. Units are cm relative to the table surface."""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from math import prod
from threading import Event
from time import monotonic

import numpy as np

from ..reach.batch import Cache, key, settings
from ..reach.limits import CURRENT, LEGACY
from ..reach.native import library
from ..reach.planning import evaluate
from ..reach.seeds import init_worker, solver
from . import curobo
from .comparison import differences
from .metrics import METRICS, aggregate, measure

log = logging.getLogger(__name__)
# Internal mask. Zero is reserved for rows still in the queue.
DONE, A, B, C, UNKNOWN, DETOUR = 1, 2, 4, 8, 16, 32
BITS = {"A": A, "B": B, "C": C}
MAX_POINTS = 2_100_000
REGIONS = {
    "robot": ((-100.0, -100.0, -50.0), (100.0, 100.0, 130.0)),
    "table": ((0.0, -100.0, 0.0), (100.0, 100.0, 50.0)),
    "park": ((-30.0, -60.0, -50.0), (30.0, 60.0, 10.0)),
}


@dataclass(frozen=True)
class Layout:
    space: str = "xyz"
    steps: tuple = (10.0, 10.0, 10.0)
    low: tuple = REGIONS["robot"][0]
    high: tuple = REGIONS["robot"][1]
    height: float | None = None
    paths: bool = False
    comparison: bool = False
    analysis: bool = False
    yaw: bool = False

    def __post_init__(self):
        if self.space not in ("xy", "xyz", "point"):
            raise ValueError("Unknown grid")
        for values in (self.steps, self.low, self.high):
            if len(values) != 3 or any(type(v) not in (float, int) or not -1000 <= v <= 1000 for v in values):
                raise ValueError("Invalid grid")
        if min(self.steps) < 0.1 or any(a >= b for a, b in zip(self.low, self.high)):
            raise ValueError("Invalid bounds")
        if self.space != "point" and self.total > MAX_POINTS:
            raise OverflowError("Too many points")

    @property
    def shape(self):
        return tuple(
            1 if self.space == "xy" and i == 2 else int(np.floor((b - a) / s + 1e-9)) + 1
            for i, (a, b, s) in enumerate(zip(self.low, self.high, self.steps))
        )

    @property
    def total(self):
        return prod(self.shape) if self.space != "point" else 0

    def axes(self):
        a = [np.round(lo + np.arange(n) * step, 8) for lo, step, n in zip(self.low, self.steps, self.shape)]
        if self.space == "xy":
            a[2] = np.array([self.height], float)
        return a

    def points(self, indices):
        grid = np.stack(np.unravel_index(indices, self.shape), axis=-1)
        pts = np.round(grid * np.asarray(self.steps, dtype=float) + self.low, 8)
        if self.space == "xy":
            pts[..., 2] = self.height
        return pts

    def nearest(self, cm):
        return tuple(int(np.argmin(abs(v - c))) for v, c in zip(self.axes(), cm))

    def order(self, center, slices):
        # Rank exact lattice indices by powers of two, then proximity.
        shape = self.shape
        coords = np.indices(shape, dtype=np.int32).reshape(3, -1)
        d = np.zeros(self.total, dtype=np.float32)
        near = np.zeros(self.total, bool)
        for i, (idx, c) in enumerate(zip(coords, self.nearest(center))):
            delta = idx - c
            d += (delta * self.steps[i]) ** 2
            if i in slices and shape[i] > 1:
                near |= delta == 0
        stride = 1
        while self.total / stride ** sum(n > 1 for n in shape) > 1800 and stride < 64:
            stride *= 2
        rank = np.zeros(self.total, np.uint8)
        common = np.bitwise_or.reduce(coords, axis=0)
        while stride > 1:
            rank += common % stride != 0
            stride //= 2
        rank[near] = 0
        return np.lexsort((d, rank))


def mask(r):
    return (
        DONE
        | (A if r["A"] else 0)
        | (B if r["B"] else 0)
        | (C if r["C"] else 0)
        | (UNKNOWN if r["B"] and r["status"] in {"timeout", "review_failed", "invalid_start"} else 0)
        | (DETOUR if r["C"] and r["paths"][0]["kind"] == "C2" else 0)
    )


def counts(rows, paths):
    n = lambda bit: int(np.count_nonzero(rows & bit))
    return {
        "done": n(DONE),
        "A": n(A),
        "B": n(B),
        "C": n(C) if paths else None,
        "C1": n(C) - n(DETOUR) if paths else None,
        "C2": n(DETOUR) if paths else None,
        "unknown": n(UNKNOWN) if paths else None,
    }


def cache_id(task, paths):
    return ("studio-v2-c:" if paths else "studio-v2-b:") + key(task)


def compute(task, point, paths, cancel, cached, analysis=False, yaw=False):
    if analysis:
        r = evaluate(task, point, preview=True, single=True, cancel=cancel)
        return {k: r[k] for k in ("A", "B", "C", "status")} | {
            "paths": [],
            "metrics": aggregate(measure(task, r["free"], cancel)),
        }
    # Bound the per-angle detour search. Inconclusive results are never cached.
    options = {"budgets": (0.2,)} if yaw else {}
    r = evaluate(task, point, preview=not paths, cancel=cancel, cached=cached, **options)
    # Store a witness, not every failed seed, and always recheck before reuse.
    return {k: r[k] for k in ("A", "B", "C", "status")} | {
        "solutions": (r["free"] or r["solutions"])[:1],
        "paths": r["paths"][:1],
    }


class Scan:
    """One generation. The UI thread owns the masks, the worker owns SQLite."""

    def __init__(self, folder, task, layout, center, slices=(), reference=None):
        self.folder = folder
        self.task = task
        self.layout = layout
        self.center = center
        self.slices = slices
        self.reference = reference
        self.tasks = [task]
        if layout.comparison:
            baseline = CURRENT if task.limits == LEGACY else LEGACY
            self.tasks.append(reference.apply(task) if reference else replace(task, limits=baseline))
        self.rows = np.zeros((len(self.tasks), layout.total), dtype=np.uint8)
        self.metrics = np.full((layout.total, 5), np.nan, np.float32) if layout.analysis else None
        self.cancel = Event()
        self.pause = Event()
        self.state = "waiting"
        self.backend = "local"
        self.hits = 0
        self.elapsed = 0.0
        self.stats = [counts(row, layout.paths) for row in self.rows]
        self.revision = 0
        self.differences = {}

    def delta(self, layer):
        if len(self.tasks) != 2 or layer not in BITS or (layer == "C" and not self.layout.paths):
            return None
        if layer not in self.differences:
            self.differences[layer] = differences(
                self.rows, BITS[layer], DONE, UNKNOWN if layer == "C" else 0
            )
        return self.differences[layer]

    def update(self, changes, hits, elapsed, state):
        for group, ids, masks, *score in changes:
            self.rows[group, ids] = masks
            if score:
                self.metrics[ids] = score[0]
        self.stats = [counts(row, self.layout.paths) for row in self.rows]
        self.hits = hits
        self.elapsed = elapsed
        self.state = state
        self.differences.clear()
        self.revision += 1

    def groups(self):
        return enumerate(self.tasks)

    def run(self, emit):
        start = monotonic()
        last = start
        changes = []
        hits = 0

        def publish(status="running", force=False):
            nonlocal changes, last
            now = monotonic()
            if force or now - last >= 0.18:
                emit(self, changes, hits, now - start, status)
                changes = []
                last = now

        def gate():
            if self.pause.is_set():
                publish("paused", True)
                while self.pause.is_set() and not self.cancel.wait(0.04):
                    pass
            if self.cancel.is_set():
                raise CancelledError

        try:
            gate()
            order = self.layout.order(self.center, self.slices)
            cache = Cache(self.folder)
            try:
                workers = min(6, max(1, (os.cpu_count() or 4) - 2)) if library() else 2
                with ThreadPoolExecutor(
                    workers,
                    thread_name_prefix="grid",
                    initializer=init_worker if library() else None,
                    initargs=({},),
                ) as pool:
                    for g, task in self.groups():
                        gate()
                        # Do not plan from an out-of-profile start. Still measure A and B.
                        invalid = self.layout.paths and not task.limits.accepts(task.scene.start)
                        paths = self.layout.paths and not invalid
                        cid = ("metrics-v1:" if self.layout.analysis else "") + cache_id(task, paths)
                        endpoint_id = cache_id(task, False)
                        e = solver(task)
                        use_gpu = not (self.layout.yaw or self.layout.analysis) and curobo.enabled(task)
                        gpu_id = curobo.endpoint_id(task) if use_gpu else None
                        if use_gpu:
                            self.backend = "curobo" if len(self.tasks) == 1 else "mixed"
                        for first in range(0, len(order), 4096):
                            gate()
                            idx = order[first : first + 4096]
                            points = self.layout.points(idx)
                            inside = (
                                np.linalg.norm(
                                    points * 0.01 + [0, 0, task.scene.height] + e.delta - e.origin, axis=1
                                )
                                <= e.radius + 1e-12
                            )
                            changes.append((g, idx[~inside], DONE))
                            pending = {}
                            writes = {}
                            todo = list(zip(idx[inside], points[inside]))
                            exhausted = False

                            def append(i, r, invalid=invalid, g=g):
                                code = mask(r)
                                if invalid and r["B"]:
                                    code |= UNKNOWN
                                changes.append(
                                    (g, i, code, r["metrics"]) if r.get("metrics") else (g, i, code)
                                )

                            # A and B are computed remotely. C always uses the local planner.
                            remote = {}
                            if use_gpu and todo:
                                remote_id = gpu_id + (":paths" if paths else "")
                                remaining = []
                                for i, pt in todo:
                                    hit = cache.get(remote_id, tuple(pt))
                                    if hit is None:
                                        remaining.append((i, pt))
                                    else:
                                        hits += 1
                                        append(i, hit)
                                todo = remaining
                                gate()
                                if todo:
                                    try:
                                        remote = curobo.scan_chunk(
                                            e, self.layout, np.array([i for i, _ in todo]), self.cancel, paths
                                        )
                                    except CancelledError:
                                        raise
                                    except Exception:
                                        log.warning("cuRobo unavailable, continuing on Mac", exc_info=True)
                                        use_gpu = False
                                        self.backend = "fallback"
                                    gate()
                                if remote:
                                    cid = remote_id
                                    if not paths:
                                        for i, pt in todo:
                                            append(i, remote[i])
                                        cache.put_many(cid, {tuple(pt): remote[i] for i, pt in todo})
                                        publish()
                                        continue
                                elif not use_gpu:
                                    cid = cache_id(task, paths)
                            todo = iter(todo)
                            while pending or not exhausted:
                                gate()
                                while len(pending) < workers * 2 and not exhausted:
                                    try:
                                        i, pt = next(todo)
                                    except StopIteration:
                                        exhausted = True
                                        break
                                    point = tuple(pt)
                                    r = cache.get(cid, point)
                                    if r is not None:
                                        hits += 1
                                        append(i, r)
                                        continue
                                    prior = (
                                        remote.get(i)
                                        if remote
                                        else (cache.get(endpoint_id, point) if paths else None)
                                    )
                                    if prior and not prior["B"]:
                                        if remote:
                                            writes[point] = prior
                                        else:
                                            hits += 1
                                        append(i, prior)
                                        continue
                                    f = pool.submit(
                                        compute, task, point, paths, self.cancel, prior, self.layout.analysis, self.layout.yaw
                                    )
                                    pending[f] = (i, point)
                                if pending:
                                    done, _ = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                                    for f in done:
                                        i, point = pending.pop(f)
                                        r = f.result()
                                        if not mask(r) & UNKNOWN:
                                            writes[point] = r
                                        append(i, r)
                                if len(writes) >= 48 or (writes and monotonic() - last >= 0.18):
                                    cache.put_many(cid, writes)
                                    writes.clear()
                                publish()
                            if writes:
                                cache.put_many(cid, writes)
                            publish()
            finally:
                cache.close()
            publish("complete", True)
        except CancelledError:
            publish("cancelled", True)
        except Exception:
            log.exception("Workspace scan failed")
            publish("failed", True)

    def export(self, kind):
        grid = self.layout
        doc = {
            "backend": self.backend,
            "axes_cm": [a.tolist() for a in grid.axes()],
            "step_cm": grid.steps,
            "space": grid.space,
            "shape": grid.shape,
            "planned": grid.paths,
            "total": grid.total,
            "status": self.state,
            "legend": {"evaluated": DONE, "A": A, "B": B, "C": C, "unknown": UNKNOWN, "C2": DETOUR},
            "order": "C order (Z fastest), bit masks. 0 = pending. C not evaluated unless planned.",
            "groups": [],
        }
        lines = [
            "# Tron2 GUI · 工作空间扫描 / Workspace scan",
            "",
            f"{grid.space.upper()} · {self.task.side} · {grid.steps} cm · {self.state} · {grid.total} 点 / points",
            f"PYR {self.task.pyr}° · {self.task.offset} mm",
            "当前腕部上限按主控包估算，待实机验证。/ Current wrist coupling is an unverified estimate.",
            "统计为有限搜索找到的结果。/ Counts describe witnesses found within the search budget.",
            "",
            "A 关节限位 / Joint limits · B 终点无碰撞 / Collision-free endpoint · C 已找到路径 / Path found",
            "— 未计算 / Not evaluated · ? 超时、起点无效或复核失败 / Inconclusive",
            "",
            "| 限位 / Limits | 已算 / Done | A | B | C | C1 | C2 | ? |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        # The complete lattice also includes points on the base side of the desk.
        x, y, z = grid.axes()
        scene = self.task.scene
        u, v, high = scene.above_table(x[:, None], y[None, :], z)
        region = (u & v)[:, :, None] & high[None, None, :]
        x0, x1, y0, y1 = scene.table_bounds_cm
        title = f"## 桌面上方 / Above table · X {x0:g}…{x1:g} cm · Y {y0:g}…{y1:g} cm"
        if scene.table_yaw:
            title += f" · table frame {np.rad2deg(scene.table_yaw):.2f}°"
        if not scene.table_enabled:
            title = "## 桌面关闭 / Table disabled"
        table_lines = ["", title, "", *lines[-2:]]
        for task, stats, row in zip(self.tasks, self.stats, self.rows):
            config = settings(task)
            config.pop("j7", None)
            name = task.limits.name
            label = name
            if len(self.tasks) == 2:
                label = ("当前 Selected" if task is self.task else "对照 Reference") + " · " + name
            lines.append(
                "| "
                + label
                + " | "
                + " | ".join(str(n) if n is not None else "—" for n in stats.values())
                + " |"
            )
            subset = row.reshape(grid.shape)[region]
            table = counts(subset, grid.paths)
            table_lines.append(
                "| "
                + label
                + " | "
                + " | ".join(str(n) if n is not None else "—" for n in table.values())
                + " |"
            )
            doc["groups"].append(
                {
                    "profile": name,
                    "settings": config,
                    "counts": stats,
                    "table_counts": table,
                    "table_total": int(subset.size),
                }
            )
            if kind == "json":
                doc["groups"][-1]["mask"] = row.tolist()
        if len(self.tasks) == 2:
            doc["difference"] = {k: self.delta(k) for k in BITS}
            lines += ["", "## 对比条件 / Experiment conditions", ""]
            for title, t in zip(("当前 / Selected", "对照 / Reference"), self.tasks):
                lines.append(f"- {title} · {t.side} · {t.limits.name} · PYR {t.pyr}° · {t.offset} mm")
            lines += [
                "",
                "| 层 / Layer | 共同 / Both | 仅当前 / Selected only | 仅对照 / Reference only | 均未通过 / Neither | 未确定 / Unknown | 待算 / Pending |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for k, v in doc["difference"].items():
                if v is not None:
                    lines.append("| " + k + " | " + " | ".join(map(str, v.values())) + " |")
        if self.metrics is not None:
            doc["metrics"] = METRICS
            use = np.isfinite(self.metrics[:, 0])
            doc["summary"] = (
                {k: [float(col[use].min()), float(col[use].max())] for k, col in zip(METRICS, self.metrics.T)}
                if use.any()
                else {}
            )
            if kind == "json":
                doc["values"] = {int(i): self.metrics[i].tolist() for i in np.flatnonzero(use)}
        if kind == "json":
            return json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
        return (
            "\n".join(lines + table_lines) + "\n\n```json\n" + json.dumps(doc, indent=2) + "\n```\n"
        ).encode()
