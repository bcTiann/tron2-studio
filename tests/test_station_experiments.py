"""Offline experiments share a grid and a scene, but never a target or cached witness."""

import json
from concurrent.futures import CancelledError
from dataclasses import asdict, replace
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT, LEGACY
from tron2_pose_studio.reach.world import Scene, Task, World

REACH = find_spec("ompl") is not None
if REACH:
    from tron2_pose_studio.reach.planning import evaluate
    from tron2_pose_studio.station.comparison import Reference
    from tron2_pose_studio.station.nearby import move_grasp, probes, search_nearby
    from tron2_pose_studio.station.project import read_reference
    from tron2_pose_studio.station.scan import (
        DONE,
        UNKNOWN,
        B,
        C,
        Layout,
        Scan,
        cache_id,
    )
    from tron2_pose_studio.station.target import Target


@skipUnless(REACH, "Optional planner")
class ExperimentTests(TestCase):
    def setUp(self):
        self.task = Task(Scene("xml", "urdf", ()), limits=CURRENT)
        self.point = (45, 10, 3.5)

    def test_comparison_categories(self):
        j = Scan(None, self.task, Layout(comparison=True, paths=True), self.point)
        self.assertEqual(j.tasks[1].limits, LEGACY)
        j.rows = np.asarray(
            [[1 | C, 1 | C, 1, 1, 1 | C, 0], [1 | C, 1, 1 | C, 1, 1 | UNKNOWN, DONE]], np.uint8
        )
        self.assertEqual(list(j.delta("C").values()), [1, 1, 1, 1, 1, 1])
        self.assertEqual(j.delta("B")["neither"], 5)
        self.assertEqual(j.delta("B")["pending"], 1)

    def test_custom_reference_roundtrip(self):
        custom = replace(CURRENT, name="custom", wrist=1.3)
        r = Reference.capture(replace(self.task, limits=custom)).edit(["right", [3, 4, 5], 30, "keep"])
        self.assertEqual(read_reference(json.loads(json.dumps({"reference": asdict(r)}))), r)
        self.assertIsNone(read_reference({}))
        updated = replace(self.task, scene=replace(self.task.scene, height=-0.5))
        peer = r.apply(updated)
        self.assertIs(peer.scene, updated.scene)
        self.assertEqual((peer.side, peer.offset, peer.pyr, peer.limits), ("right", 30, (3, 4, 5), custom))
        for bad in [
            ["left", [1, 2], 42, "keep"],
            ["right", [1, 2, 3], np.nan, "legacy"],
            ["other", [1, 2, 3], 30, "keep"],
        ]:
            with self.assertRaises(ValueError):
                r.edit(bad)

    def test_search_is_bounded_and_cancellable(self):
        rows = list(probes(self.task, self.point))
        self.assertEqual(len(rows), 54)
        for axis, delta, task, pt in rows:
            changes = np.array([*pt, *task.pyr]) - np.array([*self.point, *self.task.pyr])
            self.assertEqual(np.count_nonzero(changes), 1)
            self.assertEqual(changes[axis], delta)
        stop = Event()
        stop.set()
        with self.assertRaises(CancelledError):
            search_nearby(self.task, self.point, stop)

    def test_suggested_grasp_with_other_frames_and_pivots(self):
        for pivot in ("grasp", "tcp"):
            for frame in ("table", "base", "tool"):
                t = Target(-0.48)
                t.pivot = pivot
                t.reference(frame)
                t.retip(30)
                row = {"cm": self.point, "pyr": (5, 10, 15)}
                move_grasp(t, row)
                np.testing.assert_allclose(t.goal(), [self.point, row["pyr"]], atol=1e-9)
                self.assertEqual((t.offset, t.frame, t.pivot), (30, frame, pivot))


@skipUnless(REACH and assets.CACHE.is_dir(), "Optional planner and local model")
class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal), limits=CURRENT)

    def test_only_suggest_verified_witnesses(self):
        original = replace(self.task, pyr=(0, 0, 0))
        point = (45, 10, 3.5)
        alternatives = search_nearby(original, point, Event())
        self.assertTrue(alternatives)
        self.assertEqual(original.pyr, (0, 0, 0))
        self.assertEqual(len(alternatives), len({r["axis"] for r in alternatives}))
        for row in alternatives:
            t = replace(original, pyr=row["pyr"])
            result = evaluate(t, row["cm"], single=True, preview=True)
            self.assertTrue(result["B"])
            if row["direct"]:
                w = World(t)
                self.assertTrue(
                    any(
                        w.endpoint(q, t.target(row["cm"])) and w.check([t.start, q], 0.005)
                        for q in result["free"]
                    )
                )

    def test_independent_scan_and_cache(self):
        ref = Reference("right", (0, 0, 0), 30, CURRENT)
        grid = Layout(
            space="xy", height=3.5, low=(40, 5, 0), high=(45, 10, 4), steps=(5, 5, 5), comparison=True
        )
        with TemporaryDirectory() as folder:
            j = Scan(folder, self.task, grid, (40, 10, 3.5), reference=ref)
            j.run(lambda job, *v: job.update(*v))
            self.assertEqual(j.state, "complete")
            self.assertNotEqual(*[cache_id(t, False) for t in j.tasks])
            for t, mask in zip(j.tasks, j.rows):
                for i, value in enumerate(mask):
                    self.assertEqual(bool(value & B), evaluate(t, grid.points(i), preview=True)["B"])
            report = json.loads(j.export("json"))
            self.assertIsNone(report["difference"]["C"])
            self.assertEqual(sum(report["difference"]["B"].values()), grid.total)
            self.assertEqual(report["groups"][1]["settings"]["side"], "right")
            self.assertIn("Reference only", j.export("md").decode())
