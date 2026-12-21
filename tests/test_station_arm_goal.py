"""Target joint edits affect the endpoint, never the measured start."""

from importlib.util import find_spec
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import SLICES, Scene, Task, World
from tron2_pose_studio.station.target import Target

if find_spec("ompl"):
    from tron2_pose_studio.station.app import Station, reviewed
    from tron2_pose_studio.station.dual import pair_tasks, solve_pair
    from tron2_pose_studio.station.sequence import exact


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires the local model and planning")
class ArmGoalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.scene = Scene.load(args.collision_xml, cal)

    def setUp(self):
        s = self.s = Station.__new__(Station)
        s.scene = self.scene
        s.side = "left"
        s.limits = CURRENT
        s.page = "workspace"
        s.dragging = s.dual = False
        s.program = Mock(preview=False)
        s.vision = Mock(inspect=False)
        s.pinned = s.result = None
        s.index = 0
        s.target = Target(self.scene.height)
        s.invalidate = Mock(side_effect=self.refresh)

    def refresh(self):
        s = self.s
        s.pinned = s.target.bound_joints(s.side, s.limits)

    def test_edit_retains_start_and_exact_endpoint(self):
        for side in ("left", "right"):
            s = self.s
            s.side = side
            s.target = Target(self.scene.height)
            s.target.reference("tool")
            s.target.offset = 30
            s.target.pivot = "tcp"
            s.edit_arm_goal([side, "start", None])
            q0 = np.array(self.scene.start[SLICES[side]])
            desired = q0.copy()
            desired[0] += np.deg2rad(0.8)
            s.edit_arm_goal([side, 0, float(np.rad2deg(desired[0]))])
            self.assertIs(s.scene, self.scene)
            np.testing.assert_allclose(s.pinned, desired, atol=1e-10)
            task, cm = s.task()
            self.assertTrue(World(task).endpoint(desired, task.target(cm)))
            cancel = Event()
            result = reviewed([(task, cm)], cancel, exact, task, cm, s.pinned, True, cancel)
            self.assertEqual(result["status"], "ok")
            np.testing.assert_allclose(result["route"].vertices[-1], desired)
            s.target.tcp[0] += 0.01
            self.refresh()
            self.assertIsNone(s.pinned)

    def test_selected_branch_and_wrist_coupling(self):
        s = self.s
        selected = list(self.scene.start[:7])
        selected[4] = 0.1
        selected[5] = 0.7
        s.result = {"free": [list(self.scene.start[:7]), selected]}
        s.index = 1
        self.assertEqual(s.goal_controls()["source"], "ik")
        s.edit_arm_goal(["left", 6, 150])
        np.testing.assert_allclose(s.pinned[:6], selected[:6])
        self.assertLessEqual(abs(s.pinned[6]) + 0.7, CURRENT.wrist + 1e-10)
        self.assertEqual(s.goal_controls()["source"], "joint")
        s.edit_arm_goal(["left", "ik", None])
        self.assertIsNone(s.pinned)
        with self.assertRaises(ValueError):
            s.edit_arm_goal(["right", 0, 0])

    def test_dual_reaches_both_exact_postures(self):
        s = self.s
        targets = []
        pins = []
        for side in ("left", "right"):
            s.side = side
            s.target = Target(self.scene.height)
            s.edit_arm_goal([side, "start", None])
            s.edit_arm_goal([side, 0, float(np.rad2deg(s.pinned[0])) + 0.5])
            targets.append(s.target)
            pins.append(s.pinned)
        tasks = pair_tasks(*s.task(), targets[0])
        result = solve_pair(tasks, True, Event(), pins)
        self.assertEqual(result["status"], "ok")
        np.testing.assert_allclose(result["paths"][0]["path"][-1], np.concatenate(pins))
        self.assertTrue(World(Task(s.scene, limits=CURRENT)).within(pins[0]))
