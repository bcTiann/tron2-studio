"""Fixed pitch/roll sweep. Each entry is an independently checked Tron2 GUI pose."""

import json
from dataclasses import replace

import numpy as np

from ..reach.batch import settings
from .scan import B, C, DETOUR, DONE, UNKNOWN, Scan, counts

YAWS = tuple(range(-180, 180, 15))


class YawScan(Scan):
    def __init__(self, *args):
        super().__init__(*args)
        self.samples = np.zeros((len(YAWS), self.layout.total), np.uint8)
        self.selected = None
        self.progress_count = 0
        self.kind = "path"
        self.available = np.zeros(self.layout.total, np.uint8)
        self.reached = 0

    def groups(self):
        pitch, _, roll = self.task.pyr
        # Interleave the two finger orders so partial results cover both sides.
        for i in (0, 6, 12, 18, *[j for j in range(len(YAWS)) if j % 6]):
            yield i, replace(self.task, pyr=(pitch, YAWS[i], roll))

    def accepted(self, codes):
        if self.kind == "direct":
            return codes & (C | DETOUR) == C
        return codes & (B if self.kind == "end" else C) != 0

    def filter(self, kind):
        if kind != self.kind:
            self.kind = kind
            self.available[:] = self.accepted(self.samples).sum(axis=0)
            self.reached = int(np.count_nonzero(self.available))
            self.revision += 1

    def update(self, changes, hits, elapsed, state):
        # The worker sends each (angle, grid index) exactly once.
        for angle, idx, codes in changes:
            self.samples[angle, idx] = codes
            self.available[idx] += self.accepted(self.samples[angle, idx])
            self.progress_count += np.size(idx)
            self.rows[0, idx] |= codes
        self.reached = int(np.count_nonzero(self.available))
        self.stats = [counts(self.rows[0], True)]
        self.hits, self.elapsed, self.state = hits, elapsed, state
        self.revision += 1

    def select(self, point):
        self.selected = int(np.ravel_multi_index(self.layout.nearest(point), self.layout.shape))
        self.revision += 1

    def detail(self):
        pitch, _, roll = self.task.pyr
        data = dict(pitch=pitch, roll=roll, side=self.task.side, step=15, size=len(YAWS),
                    done=int(self.progress_count), points=self.reached, selected=None)
        if self.selected is None:
            return data
        codes = self.samples[:, self.selected]
        ok = self.accepted(codes)
        angles = [y for y, good in zip(YAWS, ok) if good]

        def status(code):
            if not code & DONE:
                return "pending"
            if code & C:
                return "via" if code & DETOUR else "direct"
            if code & UNKNOWN:
                return "unknown"
            return "endpoint" if code & B else "miss"

        data["selected"] = dict(
            cm=self.layout.points(self.selected).tolist(),
            angles=angles,
            axes=len({y % 180 for y in angles}) if abs(pitch) == 90 else None,
            states=[status(c) for c in codes],
        )
        return data

    def export(self, kind):
        grid = self.layout
        pitch, _, roll = self.task.pyr
        doc = dict(
            settings=settings(self.task), yaw_deg=YAWS, pitch_deg=pitch, roll_deg=roll,
            axes_cm=[a.tolist() for a in grid.axes()], shape=grid.shape, order="C (Z fastest)",
            layer=self.kind, status=self.state, selected=self.detail(),
            legend={"pending": 0, "done": DONE, "endpoint": B, "path": C, "via": DETOUR, "unknown": UNKNOWN},
        )
        if kind == "json":
            doc["mask_by_yaw"] = self.samples.tolist()
            doc["count"] = self.available.tolist()
            return json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
        return (
            f"# TRON2 · Yaw coverage · {self.task.side}\n\n"
            f"Pitch {pitch:g}°, Roll {roll:g}°, Yaw −180°…165° / 15°, {self.kind}\n\n"
            f"{self.reached}/{grid.total} points with at least one result. "
            f"{self.progress_count}/{self.samples.size} poses evaluated.\n\n"
            + json.dumps(doc, ensure_ascii=False, indent=2)
        ).encode()
