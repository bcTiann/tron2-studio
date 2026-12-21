"""Stage two. Deterministic grid, scene revisions and offline solver integration."""

import json
from dataclasses import replace
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task

HAS_REACH = find_spec("ompl") is not None
if HAS_REACH:
    from tron2_pose_studio.station.mapview import shell
    from tron2_pose_studio.station.scan import (
        DONE,
        REGIONS,
        UNKNOWN,
        A,
        B,
        C,
        Layout,
        Scan,
        counts,
        mask,
    )
    from tron2_pose_studio.station.survey import Survey


@skipUnless(HAS_REACH, "Requires reach")
class GridTests(TestCase):
    def test_grid_lattice(self):
        self.assertEqual(Layout().total, 8379)
        grid = Layout(low=REGIONS["table"][0], high=REGIONS["table"][1])
        self.assertEqual(grid.total, 1386)
        self.assertEqual(replace(grid, space="xy", height=3.5, steps=(5, 5, 10)).total, 861)
        grid = replace(grid, steps=(3, 7.5, 6.25))
        self.assertEqual(grid.shape, (34, 27, 9))
        pts = grid.points([0, grid.total - 1])
        np.testing.assert_allclose(pts, [[0, -100, 0], [99, 95, 50]])
        order = grid.order((42, 5, 6.25), (1, 2))
        np.testing.assert_array_equal(np.sort(order), np.arange(grid.total))
        np.testing.assert_allclose(grid.points(order[0]), [42, 5, 6.25])
        xy = replace(grid, space="xy", height=4.123)
        self.assertEqual(xy.shape[-1], 1)
        self.assertEqual(xy.points(0)[2], 4.123)
        for steps in ((0, 1, 1), (1, np.nan, 1), (1, 1)):
            with self.assertRaises(ValueError):
                Layout(steps=steps)
        with self.assertRaises(OverflowError):
            Layout(steps=(0.1, 0.1, 0.1))

    def test_robot_table_and_park_preserve_custom_spacing(self):
        with patch("tron2_pose_studio.station.survey.MapView"):
            survey = Survey(Mock(), Mock(), "")
        self.addCleanup(survey.close)
        survey.action("step", [0, 5], None)
        for region in ("table", "park", "robot"):
            survey.action("region", region, None)
            self.assertEqual((survey.grid.low, survey.grid.high), REGIONS[region])
            self.assertEqual(survey.grid.steps, (5, 5, 5))
        survey.action("region", [[-5, -5, -40], [10, 5, 10]], None)
        self.assertEqual(survey.grid.low, (-5, -5, -40))
        self.assertIn(-35, survey.grid.axes()[2])

    def test_shell_respects_gaps(self):
        grid = Layout(low=(0, 0, 0), high=(20, 1, 1), steps=(10, 10, 10))
        points, faces = shell(np.array([True, False, True]), grid, 0.0)
        self.assertEqual(len(faces), 24)
        self.assertAlmostEqual(points[:, 0].min(), -0.05)
        self.assertAlmostEqual(points[:, 0].max(), 0.25)
        self.assertEqual(len(shell(np.array([1, 1, 0]), grid, 0.0)[1]), 20)
        self.assertIsNone(shell(np.zeros(3), grid, 0.0))

    def test_unknown_is_not_negative(self):
        code = mask({"A": True, "B": True, "C": False, "status": "timeout"})
        self.assertTrue(code & UNKNOWN)
        rows = np.array([0, DONE, DONE | A, code, DONE | A | B | C])
        self.assertEqual(
            counts(rows, True), {"done": 4, "A": 3, "B": 2, "C": 1, "C1": 1, "C2": 0, "unknown": 1}
        )
        self.assertIsNone(counts(rows, False)["C"])

    def test_invalidation(self):
        with patch("tron2_pose_studio.station.survey.MapView"):
            survey = Survey(Mock(), Mock(), "")
        self.addCleanup(survey.close)
        task = Task(Scene("", "", ()), limits=CURRENT)

        def sync(point=(40.0, 10.0, 3.5), t=task):
            survey.sync(t, point, False)

        sync()
        first = survey.job
        self.assertFalse(survey.tick(False))
        survey.deadline = 0
        self.assertFalse(survey.tick(True))
        for k, v in [("slice", 2), ("opacity", 65), ("radius", 8), ("envelope", None), ("layer", "A")]:
            survey.action(k, v, None)
            sync((50, 20, 4.5))
            self.assertIs(survey.job, first)
        survey.action("space", "xy", None)
        sync()
        self.assertTrue(first.cancel.is_set())
        xy = survey.job
        sync((5, -10, 3.5))
        self.assertIs(survey.job, xy)
        sync((5, -10, 4))
        self.assertIsNot(survey.job, xy)
        old = survey.job
        sync((5, -10, 4), replace(task, pyr=(30, 0, 0)))
        self.assertTrue(old.cancel.is_set())
        survey.progress(old, [], 0, 0, "complete")
        self.assertEqual(survey.job.state, "waiting")
        survey.action("control", "cancel", None)
        self.assertEqual(survey.job.state, "cancelled")
        self.assertFalse(survey.tick(False))
        survey.action("control", "resume", None)
        sync()
        survey.sync(task, (5, 1, 3), True)
        self.assertIsNone(survey.job)


@skipUnless(HAS_REACH and assets.CACHE.is_dir(), "Requires local model + reach")
class SurveyModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal), limits=CURRENT)

    def test_park_targets_and_nearest_grid_points_for_each_arm(self):
        from tron2_pose_studio.reach.planning import evaluate
        from tron2_pose_studio.station.app import Station
        from tron2_pose_studio.station.isaac import stack_blocks_scene
        from tron2_pose_studio.station.target import Target

        app = Station.__new__(Station)
        app.scene = stack_blocks_scene(self.task.scene)
        app.page = "workspace"
        app.link = Mock(owner=None, busy=False)
        app.vision = Mock(inspect=False)
        app.program = Mock(preview=False)
        app.server = Mock()
        app.server.get_clients.return_value = {}
        app.invalidate = Mock()
        app.limits = CURRENT
        app.dual = False
        app.isaac = Mock(busy=False)
        for side, sign in (("left", 1), ("right", -1)):
            app.side = side
            app.target = Target(app.scene.height)
            app.apply("align", "park", "test")
            task, cm = app.task()
            np.testing.assert_allclose(cm, [-0.0623, 16.5488 * sign, -31.919], atol=0.01)
            self.assertTrue(evaluate(task, cm, preview=True, single=True)["B"])
            grid = Layout()
            pt = grid.points(np.ravel_multi_index(grid.nearest(cm), grid.shape))
            np.testing.assert_allclose(pt, [0, sign * 20, -30])
            self.assertTrue(evaluate(task, pt, preview=True)["B"])
            app.target.retip(0)
            app.apply("align", "park", "test")
            np.testing.assert_allclose(app.task()[1], np.add(cm, [0, 0, 4.2]), atol=1e-5)
        app.isaac.action.assert_not_called()
        self.assertEqual(app.scene.start, self.task.scene.start)

    def test_progress_cache_and_export(self):
        from tron2_pose_studio.reach.planning import evaluate

        with TemporaryDirectory() as folder:
            grid = Layout(
                space="xy", low=(35, 5, 0), high=(45, 15, 10), steps=(5, 5, 5), height=3.5, comparison=True
            )

            def run(layout):
                scan = Scan(folder, self.task, layout, (40, 10, 3.5))
                scan.run(lambda j, *values: j.update(*values))
                self.assertEqual(scan.state, "complete")
                return scan

            first = run(grid)
            for task, group in zip(first.tasks, first.rows):
                for i, code in enumerate(group):
                    expected = evaluate(task, grid.points(i), preview=True)
                    self.assertEqual(bool(code & B), expected["B"])
                    self.assertEqual(bool(code & A), expected["A"])
            again = run(grid)
            np.testing.assert_array_equal(first.rows, again.rows)
            self.assertGreater(again.hits, 0)
            data = json.loads(again.export("json"))
            self.assertEqual(len(data["groups"]), 2)
            self.assertIsNone(data["groups"][0]["counts"]["C"])
            self.assertEqual(data["groups"][0]["table_total"], 9)
            self.assertEqual(data["groups"][0]["table_counts"], data["groups"][0]["counts"])
            self.assertIn("Not evaluated", again.export("md").decode())
            path_grid = replace(grid, paths=True, comparison=False)
            paths = run(path_grid)
            self.assertGreater(paths.stats[0]["C"], 0)
            self.assertLessEqual(paths.stats[0]["C"], paths.stats[0]["B"])
            self.assertLessEqual(paths.stats[0]["B"], paths.stats[0]["A"])
            np.testing.assert_array_equal(paths.rows[0] & B, first.rows[0] & B)

    def test_cancellation(self):
        from concurrent.futures import CancelledError

        from tron2_pose_studio.reach.planning import evaluate

        event = Event()
        event.set()
        with self.assertRaises(CancelledError):
            evaluate(self.task, (40, 10, 3.5), cancel=event)
        with TemporaryDirectory() as folder:
            scan = Scan(folder, self.task, Layout(), (40, 10, 3.5))
            scan.cancel.set()
            scan.run(lambda j, *values: j.update(*values))
            self.assertEqual(scan.state, "cancelled")
            self.assertEqual(scan.stats[0]["done"], 0)
