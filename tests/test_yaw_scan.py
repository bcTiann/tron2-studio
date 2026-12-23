"""Offline tests for the workspace yaw overlay, including partial scans."""

import json
from dataclasses import replace
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task

HAS_REACH = find_spec("ompl") is not None
if HAS_REACH:
    from tron2_pose_studio.station.scan import A, B, C, DETOUR, DONE, UNKNOWN, Layout
    from tron2_pose_studio.station.survey import Survey
    from tron2_pose_studio.station.yaw_scan import YAWS, YawScan


@skipUnless(HAS_REACH, "Requires reach")
class YawTests(TestCase):
    def setUp(self):
        with patch("tron2_pose_studio.station.survey.MapView"):
            self.survey = Survey(Mock(), Mock(), "")
        self.addCleanup(self.survey.close)
        self.task = Task(Scene("", "", ()), pyr=(90, 11, 0), limits=CURRENT)
        self.survey.action("space", "xy", None)
        self.survey.action("yaw", "", None)
        self.cm = (40, 10, 3.5)
        self.survey.sync(self.task, self.cm, False)
        self.job = self.survey.job

    def test_counts_layers_and_unresolved_are_distinct(self):
        j = self.job
        j.select(self.cm)
        clear = DONE | A | B
        updates = [(i, j.selected, c) for i, c in (
            (0, clear | C), (12, clear | C | DETOUR), (1, clear | UNKNOWN), (2, DONE), (3, clear)
        )]
        j.update(updates, 0, 0, "running")
        pt = j.detail()["selected"]
        self.assertEqual(pt["angles"], [-180, 0])
        self.assertEqual(pt["axes"], 1)
        self.assertEqual(pt["states"][:5], ["direct", "unknown", "miss", "endpoint", "pending"])
        for mode, n in [("direct", 1), ("end", 4), ("path", 2)]:
            self.survey.action("yawMode", mode, None)
            self.assertEqual(j.available[j.selected], n)
            self.assertEqual(len(j.detail()["selected"]["angles"]), n)
        self.assertEqual(j.progress_count, 5)

    def test_only_yaw_and_selection_preserve_the_job(self):
        s = self.survey
        s.sync(replace(self.task, pyr=(90, -98, 0)), (30, 10, 3.5), False)
        self.assertIs(s.job, self.job)
        s.sync(self.task, self.cm, False, (90, 34, 45))
        self.assertTrue(self.job.cancel.is_set())
        self.assertEqual({t.pyr for _, t in s.job.groups()}, {(90, y, 45) for y in YAWS})
        old = s.job
        s.sync(self.task, self.cm, False, (75, 34, 45))
        self.assertIsNot(s.job, old)
        s.job.select(self.cm)
        self.assertIsNone(s.job.detail()["selected"]["axes"])
        s.sync(replace(self.task, side="right"), self.cm, False)
        self.assertIsNone(s.job.selected)
        self.assertEqual(s.job.detail()["side"], "right")
        s.action("space", "point", None)
        s.sync(self.task, self.cm, False)
        self.assertFalse(s.grid.yaw)
        self.assertIsNone(s.job)

    def test_integer_spacing_keeps_fractional_height(self):
        grid = Layout(space="xy", height=3.5, steps=(5, 5, 5), low=(0, 0, 0), high=(5, 5, 5))
        self.assertEqual(grid.points(0)[2], 3.5)

    @skipUnless(assets.CACHE.is_dir(), "Requires local model")
    def test_end_to_end_grid_cache_and_export(self):
        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        task = replace(self.task, scene=Scene.load(args.collision_xml, cal), pyr=(90, 0, 0))
        layout = Layout(space="xy", height=3.5, low=(40, 10, 0), high=(41, 11, 1), paths=True, yaw=True)
        with TemporaryDirectory() as folder:
            for _ in range(2):
                j = YawScan(folder, task, layout, self.cm)
                j.run(lambda job, *progress: job.update(*progress))
                self.assertEqual(j.state, "complete")
                self.assertEqual(j.progress_count, 24)
                self.assertTrue(np.all(j.samples & DONE))
                self.assertGreater(j.available[0], 0)
                j.select(self.cm)
                data = json.loads(j.export("json"))
                self.assertEqual(data["axes_cm"][2], [3.5])
                self.assertEqual(len(data["selected"]["selected"]["angles"]), data["count"][0])
                self.assertEqual(len(data["mask_by_yaw"]), 24)
            self.assertGreater(j.hits, 0)
