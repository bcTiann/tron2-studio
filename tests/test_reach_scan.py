"""Regression checks for the opt-in, local-only full-grid scanner."""

import os
from dataclasses import replace
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.seeds import Solver
from tron2_pose_studio.reach.world import Scene, Task, World


@skipUnless(assets.CACHE.is_dir(), "requires cached model")
class ScanTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal))

    def test_mirrored_bound_keeps_witnesses(self):
        left = Solver(self.task)
        right = Solver(replace(self.task, side="right"))
        self.assertAlmostEqual(left.radius, right.radius, places=7)
        rng = np.random.default_rng(73)
        for e in [left, right]:
            # The bound applies to the requested orientation. Use each FK
            # orientation to map the fixed tool-to-wrist displacement.
            delta = e.task.goal.T @ e.delta
            for q in rng.uniform(e.lo, e.hi, size=(200, 7)):
                pos, rot = e.world.fk(q)
                self.assertLessEqual(np.linalg.norm(pos + rot @ delta - e.origin), e.radius)

    @skipUnless(os.getenv("TRON2_REACH_LIB"), "requires built kernels")
    def test_rigid_contacts(self):
        from tron2_pose_studio.reach.native import Kernel

        rng = np.random.default_rng(420)
        for side in ("left", "right"):
            task = replace(self.task, side=side)
            e = Solver(task)
            ref = World(task)
            e.world.kernel = Kernel(e)
            for q in rng.uniform(e.lo, e.hi, size=(300, 7)):
                self.assertEqual(e.world.valid(q), ref.valid(q))
            self.assertFalse(e.world.valid(e.hi + 0.001))
            self.assertFalse(e.world.valid(np.full(7, np.nan)))

    @skipUnless(os.getenv("TRON2_REACH_LIB") and find_spec("ompl"), "requires built kernels and Reach")
    def test_scan_matches_scalar_and_replays(self):
        from tron2_pose_studio.reach.batch import Batch
        from tron2_pose_studio.reach.planning import compare

        for side, limit, sign in [("left", 87, 1), ("right", 32, -1), ("left", 43, 1)]:
            task = replace(self.task, side=side, j7=limit)
            points = [(100, 100, 50), (40, 10 * sign, 3.5), (30, 20 * sign, 3.5), (50, 25 * sign, 10)]
            reference = {pt: compare(task, pt) for pt in points}
            with TemporaryDirectory() as root:
                out = {}
                job = Batch(root, task, points, workers=2)
                job.run(out.update)
                self.assertEqual(job.cached, 0)
                again = {}
                job.run(again.update)
                self.assertEqual(job.cached, len(points))
                self.assertEqual(out, again)
            for pt in points:
                for w, old, new in zip(
                    [World(replace(task, j7=43)), World(task)], reference[pt], out[pt], strict=True
                ):
                    for stage in "ABC":
                        self.assertEqual(old[stage], new[stage])
                    for q in old["solutions"]:
                        self.assertTrue(
                            any(np.max(abs(np.subtract(q, r))) <= np.deg2rad(0.5) for r in new["solutions"])
                        )
                    for entry in new["paths"]:
                        self.assertTrue(w.check(entry["path"], 0.01))
                        self.assertTrue(w.endpoint(entry["path"][-1], task.target(pt)))
