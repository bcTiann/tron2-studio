"""No transport or fetch. Integration cases use the local, checksum-verified model."""

import json
from contextlib import redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.world import Scene, Task, World, samples

HAS_OMPL = find_spec("ompl") is not None
if HAS_OMPL:
    from tron2_pose_studio.reach.batch import Batch, Cache, grid, key, report
    from tron2_pose_studio.reach.planning import at_time, compare, evaluate, playback
    from tron2_pose_studio.reach.view import category


class OfflineTests(TestCase):
    def test_hardware_blocked(self):
        with redirect_stderr(StringIO()):
            for flags in (
                [],
                ["--enable-motion"],
                ["--read-only"],
                ["--offline", "--camera-host", "fake"],
                ["--offline", "--robot-host", "fake"],
            ):
                with self.assertRaises(SystemExit):
                    parse_options(["--reach", *flags])
        args = parse_options(["--reach", "--offline"])
        self.assertFalse(args.connect)
        self.assertTrue(args.read_only)

    def test_target_reference(self):
        task = Task(Scene("", "", ()))
        zero = replace(task, offset=0.0)
        np.testing.assert_allclose(task.target((40, 10, 3.5)), [0.4, 0.1, -0.445])
        np.testing.assert_allclose(task.target((40, 10, 3.5)), zero.target((40, 10, 3.5)))
        np.testing.assert_allclose(task.shift, [0.042 / np.sqrt(2), 0, -0.042 / np.sqrt(2)], atol=1e-10)
        self.assertAlmostEqual(task.bounds[1, 6], np.deg2rad(87))
        self.assertAlmostEqual(replace(task, j7=43).bounds[1, 6], 0.7505)

    def test_interpolation_includes_both_ends(self):
        path = [[0.0] * 7, [0.237] * 7, [0.06] * 7]
        rows = np.array(list(samples(path, 0.01)))
        self.assertLessEqual(abs(np.diff(rows, axis=0)).max(), 0.01000001)
        np.testing.assert_allclose(rows[[0, -1]], np.array(path)[[0, -1]])


@skipUnless(HAS_OMPL, "Install the reach extra")
class PlanningTests(TestCase):
    def test_grids(self):
        self.assertEqual(len(grid(False)), 861)
        self.assertEqual(len(grid(True)), 1386)
        self.assertIn((100, 100, 50), grid(True))
        self.assertIn((0, -100, 3.5), grid(False))
        with self.assertRaises(ValueError):
            grid(False, step=3)

    def test_timeout_is_unknown(self):
        a = {"C": False, "B": True, "status": "timeout"}
        b = {"C": True, "B": True, "status": "ok"}
        self.assertEqual(category([a, b], "B"), 0)
        self.assertEqual(category([a, b], "C"), 4)

    def test_replay(self):
        q, t = playback([[0.0] * 7, [0.2] * 7, [0.12] * 7])
        self.assertTrue((np.diff(t) > 0).all())
        for x, v in zip(q, t):
            np.testing.assert_allclose(at_time(q, t, v), x)
        np.testing.assert_allclose(at_time(q, t, t[1] / 2), [0.1] * 7)


@skipUnless(HAS_OMPL and assets.CACHE.is_dir(), "Requires cached model + reach extra")
class OfflineModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--reach", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal))

    def test_direct_and_mirror(self):
        for side, y in (("left", 10), ("right", -10)):
            task = replace(self.task, side=side)
            point = (40, y, 3.5)
            with patch("tron2_pose_studio.reach.planning.search", side_effect=AssertionError):
                a, b = compare(task, point)
            self.assertTrue(b["C"])
            self.assertEqual(b["paths"][0]["kind"], "C1")
            w = World(task)
            q = b["paths"][0]["path"]
            self.assertTrue(w.check(q, 0.01))
            self.assertTrue(w.endpoint(q[-1], task.target(point)))
            for stage in "ABC":
                self.assertLessEqual(a[stage], b[stage])
            for name in (
                "base_Link",
                "base_2_Link",
                "base_3_Link",
                "head_pitch_Link",
                "D405_L",
                "plate_R",
                "desk",
            ):
                self.assertIn(name, w.names)

    def test_all_goals_one_call(self):
        with patch(
            "tron2_pose_studio.reach.planning.search", return_value=([], [], [1, 5, 15], "timeout")
        ) as search:
            result = evaluate(self.task, (0, -10, 10))
        search.assert_called_once()
        self.assertGreater(len(search.call_args.args[1]), 1)
        self.assertEqual(search.call_args.args[2], (1, 5, 15))
        self.assertTrue(result["B"])
        self.assertFalse(result["C"])
        self.assertEqual(result["status"], "timeout")

    def test_cache_and_report(self):
        task = self.task
        pt = (40, 10, 3.5)
        row = compare(task, pt)
        with TemporaryDirectory() as root:
            db = Cache(root)
            db.put(key(task), pt, row)
            db.close()
            out = {}
            job = Batch(root, task, [pt])
            job.run(out.update)
            self.assertEqual(job.cached, 1)
            self.assertEqual(out[pt], row)
            self.assertNotEqual(key(task), key(replace(task, offset=0.0)))
            self.assertNotEqual(
                key(task), key(replace(task, scene=replace(task.scene, openings=(40.0, 50.0))))
            )
            data, md = report(task, out, 2)
            self.assertEqual(json.loads(data)["summary"][1]["table"]["C"], 1)
            self.assertIn("1/2", md.decode())
            self.assertNotIn(str(assets.CACHE), data.decode())

    def test_invalid_start_does_not_invalidate_endpoint(self):
        q = list(self.task.scene.start)
        q[6] = 2.0
        task = replace(self.task, scene=replace(self.task.scene, start=tuple(q)))
        r = evaluate(task, (40, 10, 3.5))
        self.assertTrue(r["A"] and r["B"])
        self.assertFalse(r["C"])
        self.assertEqual(r["status"], "invalid_start")
