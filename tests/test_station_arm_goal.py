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

    def test_contact_preview_allows_one_auto_plan_per_edit(self):
        s = self.s
        s.revision, s.auto_due, s.planner = 7, 1.0, "studio"
        s.invalidate = Mock()
        preview = dict(status="invalid_start", paths=[], scores=[], free=[[0.0] * 7],
                       contact="plate_R / wrist_roll_L_Link")
        s.finish(7, Mock(result=lambda: preview))
        self.assertFalse(s.tick_auto_plan(0.9))
        self.assertTrue(s.tick_auto_plan(1.0))
        s.invalidate.assert_called_once_with(True)
        s.finish(7, Mock(result=lambda: preview))
        self.assertFalse(s.tick_auto_plan(2.0))
        for dual, free in [(True, preview["free"]), (False, [])]:
            s.dual, s.auto_due = dual, 3.0
            s.finish(7, Mock(result=lambda: dict(preview, free=free)))
            self.assertFalse(s.tick_auto_plan(3.0))
        s.invalidate.assert_called_once_with(True)
        s.dual, s.auto_due = True, 4.0
        s.finish(7, Mock(result=lambda: dict(preview, contact="plate_R / base_Link")))
        self.assertTrue(s.tick_auto_plan(4.0))
        self.assertFalse(s.tick_auto_plan(5.0))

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

    def test_dual_scan_switch_and_pick_keep_partner(self):
        from tron2_pose_studio.station.survey import Survey

        s = self.s
        s.link = Mock(owner=None, busy=False)
        s.isaac = None
        s.editors = set()
        s.survey = Survey(Mock(), Mock(), None)
        self.addCleanup(s.survey.close)
        s.dual = True
        s.partner = Target(self.scene.height)
        s.partner.tcp[1] *= -1
        s.invalidate = Mock(side_effect=lambda: s.survey.sync(*s.task(), s.teach))
        for side, mode in (("left", "xy"), ("right", "xyz")):
            s.apply("side", side, "viewer")
            partner = s.partner.tcp.copy()
            s.apply("scan", ["space", mode], "viewer")
            job = s.survey.job
            self.assertEqual(job.task.side, side)
            self.assertEqual(job.layout.space, mode)
            point = np.array([35.0, 12.0, 20.0])
            s.apply("sample", (job, point), "viewer")
            np.testing.assert_allclose(s.target.goal()[0], point)
            np.testing.assert_array_equal(s.partner.tcp, partner)
            self.assertTrue(s.dual)
        s.apply("scan", ["space", "point"], "viewer")
        self.assertIsNone(s.survey.job)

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


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires local model")
class SeparationTests(TestCase):
    def test_mount_exit_requires_checked_route_and_fresh_measurement(self):
        from dataclasses import replace
        from tron2_pose_studio.presets import Pose
        from tron2_pose_studio.station.diagnostics import review

        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        # Rounded folded wrist, using the default model and no device calibration.
        q = (0.03, .264, -.021, -1.546, .266, .021, -.065,
             -2.094, .024, 2.112, -2.078, -.425, .158, .992, 1.039, .071)
        scene = replace(Scene.load(args.collision_xml, cal), start=q, openings=(94, 94))
        tasks, pins, cancel = [], [], Event()
        for side in ("left", "right"):
            task = Task(scene, side=side, limits=CURRENT)
            w = World(task)
            end = task.start.copy()
            if side == "right":
                end[3] += np.deg2rad(6)
            target = Target(scene.height)
            target.bind_joints(side, end, *w.fk(end))
            cm, pyr = target.goal()
            task = replace(task, pyr=tuple(pyr))
            tasks.append((task, cm))
            pins.append(end)
        self.assertFalse(w.valid(task.start))
        self.assertIn("base_Link", w.failure)
        self.assertFalse(w.mount_exit_pairs(task.start, cancel))
        from tron2_pose_studio.station.quick_poses import GOALS
        self.assertFalse(w.mount_exit_pairs(np.array(GOALS["prepare"][7:]), cancel))
        single = reviewed(tasks[1:], cancel, exact, task, cm, end, True, cancel)
        pair = reviewed(tasks, cancel, solve_pair, tasks, True, cancel, pins)
        for result in (single, pair):
            self.assertTrue(result["paths"][0]["mountExit"])
            self.assertFalse(result["C"])
            np.testing.assert_allclose(result["route"].vertices[-1, -7:], end)
        from tron2_pose_studio.station.web_motion import PathJob
        from tron2_pose_studio.station.trial_plan import proposal

        pose = Pose(q, scene.openings)
        route = single["route"]
        self.assertEqual(review(task, cm, route, pose), "checked")
        self.assertEqual(review(task, cm, pair["route"], pose, tasks), "checked")
        self.assertEqual(review(task, cm, replace(route, mount_pairs=()), pose), "collision")
        self.assertEqual(review(task, cm, replace(route, mount_pairs=((100, 101),)), pose), "collision")
        plan = proposal(task, cm, route, "test")
        job = PathJob(plan, scene, route.duration, mount_pairs=route.mount_pairs)
        commands, info = job.mount_commands(pose)
        self.assertEqual(job.method, "ServoJ")
        self.assertEqual(len(commands), info["frames"])
        np.testing.assert_allclose(commands[0], q)
        np.testing.assert_allclose(commands[-1, 7:14], end)
        np.testing.assert_allclose(commands[:, :7], np.tile(q[:7], (len(commands), 1)))
        np.testing.assert_allclose(commands[:, 14:], np.tile(q[14:], (len(commands), 1)))
        with self.assertRaises(ValueError):
            job.mount_commands(Pose(q, (0, 0)))
        with self.assertRaises(ValueError):
            job.mount_commands(Pose(tuple(np.add(q, .1)), scene.openings))
        with self.assertRaises(ValueError):
            replace(job, plan=dict(plan, waypoints=[q[7:14], GOALS["prepare"][7:]])).mount_commands(pose)
        with self.assertRaises(ValueError):
            replace(job, plan=dict(plan, schema="tron2.quick.v1")).mount_commands(pose)
        cancel.set()
        self.assertFalse(w.mount_exit_pairs(end, cancel))

    def test_wrist_exit_and_stopped_route(self):
        from dataclasses import replace
        from tron2_pose_studio.presets import Pose
        from tron2_pose_studio.station.diagnostics import review
        from tron2_pose_studio.station.trial_plan import prepare, proposal
        from tron2_pose_studio.station.timing import parameterize

        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        # Rounded regression pose with camera/closed-finger overlap.
        q = np.deg2rad([62.45, 165.97, 35.95, -119.05, -33.07, -25.86, -33.45,
                       -89.47, -2.90, 129.80, -93.54, -27.46, 36.70, 48.61, 59.52, 4.07])
        scene = replace(Scene.load(args.collision_xml, cal), start=tuple(q), openings=(0, 0))
        for side in ("right", "left"):
            task = Task(scene, side=side, limits=CURRENT)
            w = World(task)
            start = task.start
            self.assertFalse(w.valid(start))
            exit_q = w.wrist_exit()
            self.assertIsNotNone(exit_q)
            self.assertFalse(w.separating_wrist_path(start, start))
            self.assertTrue(w.separating_wrist_path(start, exit_q))
            self.assertFalse(w.exit_route([start, exit_q, start]))
            goal = exit_q + .01 * (exit_q - start)
            target = Target(scene.height)
            target.bind_joints(side, goal, *w.fk(goal))
            cm, pyr = target.goal()
            task = replace(task, pyr=tuple(pyr))
            route = parameterize([start, exit_q, goal])[0].scaled(50)
            pose = Pose(scene.start, scene.openings)
            self.assertEqual(review(task, cm, route, pose), "checked")
            commands, _ = prepare(proposal(task, cm, route, "mock"), scene, "mock", pose)
            np.testing.assert_allclose(commands[0], q)
            np.testing.assert_allclose(commands[-1, SLICES[side]], goal)
            self.assertIsNone(World(replace(task, scene=replace(scene, start=tuple(commands[-1])))).wrist_exit())
