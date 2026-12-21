"""Bounded scheduling and durable results. Only the parent accesses SQLite."""

from __future__ import annotations

import json
import os
import sqlite3
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from threading import Event

import numpy as np

from .native import library
from .planning import BUDGETS, compare, empty_result
from .seeds import init_worker, solver
from .world import VERSION


def grid(volume, height=3.5, step=5):
    step = 10 if volume else step
    if step not in (1, 2, 5, 10):
        raise ValueError("invalid step")
    return list(
        product(range(0, 101, step), range(-100, 101, step), range(0, 51, 10) if volume else [height])
    )


@lru_cache(16)
def digest(filename, mtime):
    return sha256(Path(filename).read_bytes()).hexdigest()


def settings(task):
    config = asdict(task)
    if not task.sim_single_arm:
        config.pop("sim_single_arm")
    if not task.jaw_overlap_m:
        config.pop("jaw_overlap_m")
    # Preserve existing cache keys for the original centred workbench.
    config["scene"].pop("table_size")
    if task.scene.table_enabled:
        config["scene"].pop("table_enabled")
    if not task.scene.table_yaw:
        config["scene"].pop("table_yaw")
    if not task.scene.table_y:
        config["scene"].pop("table_y")
    for name in ("xml", "urdf"):
        path = config["scene"].pop(name)
        config["scene"][name + "_sha256"] = digest(path, Path(path).stat().st_mtime_ns)
    return dict(
        schema=VERSION,
        **({"engine": "native1"} if library() else {}),
        **config,
        table_dimensions_m=task.scene.table_size,
        budgets_s=BUDGETS,
        seed=782,
        coordinates="base_Link XY cm, height cm above table; PYR deg, offset mm, joints rad",
    )


def key(task):
    return sha256(json.dumps(settings(task), sort_keys=True).encode()).hexdigest()


def pack(row):
    return zlib.compress(json.dumps(row, allow_nan=False, separators=(",", ":")).encode())


class Cache:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "reach.sqlite", timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS reach (id TEXT, x REAL, y REAL, z REAL, data BLOB, PRIMARY KEY(id,x,y,z))"
        )

    def get(self, k, pt):
        row = self.db.execute(
            "SELECT data FROM reach WHERE id=? AND x=? AND y=? AND z=?", (k, *pt)
        ).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None

    def put(self, k, pt, result):
        self.db.execute("INSERT OR REPLACE INTO reach VALUES (?,?,?,?,?)", (k, *pt, pack(result)))
        self.db.commit()

    def put_many(self, k, rows, *, uniform=False):
        # Outside-bound rows share a single immutable representation on disk.
        packed = pack(next(iter(rows.values()))) if uniform else None
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO reach VALUES (?,?,?,?,?)",
                ((k, *pt, packed or pack(row)) for pt, row in rows.items()),
            )

    def close(self):
        self.db.close()


def summary(rows, scene):
    result = []
    for group in (0, 1):

        def counts(span, group=group):
            statuses = Counter(r[group]["status"] for r in span)
            return dict(
                n=len(span),
                **{k: sum(int(r[group][k]) for r in span) for k in "ABC"},
                C1=sum(r[group]["C"] and r[group]["paths"][0]["kind"] == "C1" for r in span),
                C2=sum(r[group]["C"] and r[group]["paths"][0]["kind"].startswith("C2") for r in span),
                shared=sum(r[group]["source"] == "shared" for r in span),
                status=dict(statuses),
            )

        result.append(
            {
                "full": counts(list(rows.values())),
                "table": counts([r for p, r in rows.items() if all(scene.above_table(*p))]),
            }
        )
    return result


def report(task, rows, expected, *, arm_limit=None):
    labels = ("原厂 ±43°", f"实验 ±{task.j7}°")
    groups = ["OEM", "experiment"]
    if arm_limit is not None:
        task = replace(task, j7=arm_limit)
        groups = ["left", "right"]
        labels = (f"左臂 ±{arm_limit}°", f"右臂 ±{arm_limit}°")
    stats = summary(rows, task.scene)
    data = {
        "settings": settings(task),
        "expected": expected,
        "computed": len(rows),
        "summary": stats,
        "groups": groups,
        "points": [{"cm": pt, "results": rows[pt]} for pt in sorted(rows)],
    }
    lines = [
        "# TRON2 · 离线可达性",
        f"{task.side if arm_limit is None else 'left / right'} · PYR {task.pyr}° · 偏移 {task.offset} mm · 已算 {len(rows)}/{expected} 点",
        "各列为找到解的点数，未找到解和超时均不代表不可达。C1 直连，C2 绕行。",
    ]
    for area, title in [("full", "完整扫描范围"), ("table", "桌面上方")]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| J7 | 点数 | A | B | C | C1 | C2 | 超时 | 复用 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, item in zip(labels, stats):
            c = item[area]
            lines.append(
                f"| {label} | {c['n']} | {c['A']} | {c['B']} | {c['C']} | {c['C1']} | {c['C2']} | {c['status'].get('timeout', 0)} | {c['shared']} |"
            )
    lines.extend(
        [
            "",
            "## 参数与结果分类",
            "",
            "```json",
            json.dumps({"settings": data["settings"], "summary": stats}, ensure_ascii=False, indent=2),
            "```",
        ]
    )
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "\n".join(lines).encode()


def compare_chunk(task, points):
    return {pt: compare(task, pt) for pt in points}


def worker_pool(n):
    return ProcessPoolExecutor(n, mp_context=get_context("spawn"))


class Batch:
    def __init__(self, folder, task, points, workers=None):
        self.folder, self.task, self.points = folder, task, points
        if workers is None:
            workers = 7 if library() else 4
        cap = 8 if library() else (2 if task.power == 19 else 6)
        self.workers = min(max(1, workers), os.cpu_count() or 1, cap)
        self.pause, self.cancel = Event(), Event()
        self.cached = 0

    def run(self, update):
        cache = Cache(self.folder)
        identity = key(self.task)
        missing = []
        pending = set()
        pool = None
        try:
            hits = {}
            for pt in self.points:
                if self.cancel.is_set():
                    return
                v = cache.get(identity, pt)
                if v is not None:
                    hits[pt] = v
                else:
                    missing.append(pt)
            self.cached = len(hits)
            if hits:
                update(hits)
            if not missing:
                return
            while self.pause.is_set() and not self.cancel.is_set():
                self.cancel.wait(0.08)
            if self.cancel.is_set():
                return
            chunk = 1
            if library():
                # J7 changes limits only, so both groups share the reach sphere.
                e = solver(self.task)
                v = np.asarray(missing) * 0.01 + [0, 0, self.task.scene.height] + e.delta - e.origin
                inside = np.linalg.norm(v, axis=1) <= e.radius + 1e-12
                outside = {pt: [empty_result(), empty_result()] for pt, b in zip(missing, inside) if not b}
                if self.task.j7 == 43:
                    for pair in outside.values():
                        pair[1]["source"] = "shared"
                if outside:
                    cache.put_many(identity, outside, uniform=True)
                    update(outside)
                missing = [pt for pt, b in zip(missing, inside) if b]
                if not missing or self.cancel.is_set():
                    return
                # Submit points near the torso first. They often need a detour.
                missing.sort(key=lambda pt: -(pt[0] ** 2 + pt[1] ** 2))
                chunk = 2
                pool = ThreadPoolExecutor(self.workers, initializer=init_worker, initargs=({},))
            else:
                pool = worker_pool(self.workers)
            # Schedule small windows, rather than enqueuing the entire grid.
            while (missing or pending) and not self.cancel.is_set():
                if self.pause.is_set():
                    self.cancel.wait(0.08)
                    continue
                while missing and len(pending) < 2 * self.workers:
                    points = missing[-chunk:]
                    del missing[-chunk:]
                    pending.add(pool.submit(compare_chunk, self.task, points))
                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                changed = {}
                for f in done:
                    pending.remove(f)
                    changed.update(f.result())
                if changed:
                    cache.put_many(identity, changed)
                if changed and not self.cancel.is_set():
                    update(changed)
        finally:
            cache.close()
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
