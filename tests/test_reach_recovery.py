"""Offline endpoint regression checks. No controller connection."""

from concurrent.futures import CancelledError
from dataclasses import replace
from importlib.util import find_spec
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.recovery import recover
from tron2_pose_studio.reach.seeds import Solver
from tron2_pose_studio.reach.world import Scene, Task, World
from tron2_pose_studio.station.target import Target


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "requires cached model and planning")
class RecoveryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.scene = Scene.load(args.collision_xml, cal)

    def target(self, side="left"):
        task = Task(self.scene, side=side, offset=38, limits=CURRENT)
        # Collision-free FK witnesses missed by the 32-group shoulder seed search.
        if side == "left":
            q = [2.60054, -0.15, -3.66519, -2.389668692079075, -np.deg2rad(100), -np.pi / 4, np.pi / 4 - 0.03]
        else:
            q = [
                -2.089693966728311,
                0.15,
                -np.deg2rad(85),
                0.41782086685790487,
                -1.3962634,
                0.4338495173031822,
                1.1069468094917143,
            ]
        w = World(task)
        self.assertTrue(w.valid(q), w.failure)
        goal = Target(self.scene.height)
        goal.offset = task.offset
        goal.bind_joints(side, q, *w.fk(q))
        cm, pyr = goal.goal()
        return replace(task, pyr=tuple(pyr)), cm, np.array(q)

    def test_recovers_exact_pose_on_both_arms(self):
        from tron2_pose_studio.reach.planning import evaluate

        for side in ("left", "right"):
            with self.subTest(side=side):
                task, cm, _ = self.target(side)
                with patch.object(Solver, "checked", return_value=()):
                    result = evaluate(task, cm, single=True, preview=True)
                self.assertEqual(result["source"], "slsqp")
                self.assertEqual(result["status"], "preview")
                w = World(task)
                q = result["free"][0]
                self.assertTrue(w.endpoint(q, task.target(cm)))
                self.assertTrue(w.valid(q))
                self.assertFalse(result["paths"])

    def test_no_retry_for_fast_success_or_grid(self):
        from tron2_pose_studio.reach import planning

        task, cm, q = self.target()
        with patch.object(planning, "recover") as retry:
            with patch.object(Solver, "checked", return_value=[(q, True)]):
                self.assertTrue(planning.evaluate(task, cm, single=True, preview=True)["B"])
            with patch.object(Solver, "checked", return_value=()):
                self.assertFalse(planning.evaluate(task, cm, preview=True)["A"])
            retry.assert_not_called()

    def test_collision_cannot_be_accepted(self):
        from tron2_pose_studio.reach import planning

        task, cm, q = self.target()
        e = Solver(task)
        with (
            patch.object(planning, "solver", return_value=e),
            patch.object(e, "checked", return_value=()),
            patch.object(e.world, "valid", return_value=False),
            patch("tron2_pose_studio.reach.recovery.initial_guesses", return_value=[q]),
        ):
            result = planning.evaluate(task, cm, single=True, preview=True)
        self.assertEqual(result["status"], "endpoint_collision")
        self.assertFalse(result["free"])

    def test_cancellable_during_optimization(self):
        task, cm, _ = self.target()
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            next(recover(Solver(task), task.target(cm), cancel))
