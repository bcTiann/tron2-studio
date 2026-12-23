"""Offline Tron2 GUI regression checks. No hardware requests."""

import os
from contextlib import redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT, LEGACY, Limits, planning_start
from tron2_pose_studio.reach.world import READY, Scene, Task, World
from tron2_pose_studio.station.target import Target, turn


class StationTests(TestCase):
    def test_offline_only(self):
        with redirect_stderr(StringIO()):
            for extra in (
                [],
                ["--read-only"],
                ["--enable-motion"],
                ["--offline", "--robot-host", "host"],
                ["--offline", "--camera-host", "cam"],
            ):
                with self.assertRaises(SystemExit):
                    parse_options(["--studio", *extra])
        args = parse_options(["--studio", "--offline"])
        self.assertTrue(args.reach and args.read_only and not args.connect)

    def test_one_degree_feedback_margin_is_inclusive_only_at_start(self):
        for limits in (CURRENT, LEGACY):
            for i in range(16):
                for bound, sign in ((limits.lower, -1), (limits.upper, 1)):
                    q = np.zeros(16)
                    q[i] = bound[i] + sign * np.deg2rad(1)
                    if limits.wrist is not None and i in (6, 13):
                        q[i] = sign * (limits.wrist + np.deg2rad(1))
                    actual = q.copy()
                    self.assertTrue(limits.accepts(planning_start(q, limits)))
                    np.testing.assert_array_equal(q, actual)
                    self.assertFalse(limits.accepts(q))
                    q[i] += sign * np.deg2rad(0.001)
                    with self.assertRaises(ValueError):
                        planning_start(q, limits)

    def test_coupling(self):
        self.assertTrue(CURRENT.accepts(READY))
        for i in [5, 12]:
            for p, r in [(30, 70), (-30, 70), (30, -70), (-30, -70)]:
                q = np.array(READY)
                q[i : i + 2] = np.deg2rad([p, r])
                self.assertFalse(CURRENT.accepts(q))
                self.assertTrue(CURRENT.accepts(CURRENT.project(q)))
                self.assertAlmostEqual(CURRENT.dynamic(q)[1, i + 1], CURRENT.wrist - np.deg2rad(30))
        self.assertAlmostEqual(CURRENT.lower[1], -0.15)
        self.assertAlmostEqual(CURRENT.upper[8], 0.15)
        self.assertAlmostEqual(CURRENT.lower[14], -np.pi / 4)
        self.assertAlmostEqual(CURRENT.upper[15], 1.57)
        self.assertEqual(LEGACY.upper[6], 0.7505)
        q = list(READY)
        q[1] = -0.2
        self.assertFalse(CURRENT.accepts(q))
        self.assertTrue(LEGACY.accepts(q))

    def test_custom(self):
        lo, hi = np.rad2deg([CURRENT.lower, CURRENT.upper])
        lo[5:7] = [20, 40]
        with self.assertRaises(ValueError):
            Limits.custom(lo, hi, 59)
        custom = Limits.custom(lo, hi, 70)
        self.assertTrue(custom.accepts(custom.project(READY)))
        self.assertIsNone(Limits.custom(lo, hi, None).wrist)
        lo[10] = np.nan
        with self.assertRaises(ValueError):
            Limits.custom(lo, hi, 80)

    def test_pivots_and_frames(self):
        t = Target(-0.48)
        point = t.grasp.copy()
        tcp = t.tcp.copy()
        np.testing.assert_allclose(point, [0.4, 0.1, -0.445])
        self.assertAlmostEqual(np.linalg.norm(point - tcp), 0.042)
        t.pivot = "tcp"
        for frame in ("base", "tool", "table"):
            t.reference(frame)
            if frame == "tool":
                np.testing.assert_allclose(t.coordinates(), 0, atol=1e-10)
            t.edit(t.coordinates())
            np.testing.assert_allclose([t.grasp, t.tcp], [point, tcp])
        t.retip(83)
        np.testing.assert_allclose(t.tcp, tcp)
        t.pivot = "grasp"
        fixed = t.point.copy()
        t.retip(0)
        np.testing.assert_allclose(t.tcp, fixed)
        t.drag(point, turn([90, 36, 20]))
        cm, pyr = t.goal()
        task = Task(Scene("", "", ()), pyr=pyr, offset=t.offset)
        np.testing.assert_allclose(task.goal, t.wrist.as_matrix(), atol=1e-10)
        np.testing.assert_allclose(task.target(cm), point)


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires local model + reach")
class StationModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal), limits=CURRENT)

    def test_prior_cache_and_path(self):
        from tron2_pose_studio.reach.batch import key

        self.assertNotEqual(key(self.task), key(replace(self.task, limits=LEGACY)))
        w = World(self.task)
        out = self.task.start.copy()
        out[5:] = np.deg2rad([12.96, 86.33])
        self.assertTrue((out <= w.hi).all())
        self.assertFalse(w.check([self.task.start, out]))
        self.assertEqual(w.failure, "limits")
        self.assertFalse(w.endpoint(out, w.fk(out)[0]))

    def test_target_and_plan(self):
        from tron2_pose_studio.reach.planning import evaluate

        for side, y in [("left", 10), ("right", -10)]:
            task = replace(self.task, side=side)
            cm = (40, y, 3.5)
            r = evaluate(task, cm, single=True)
            w = World(task)
            self.assertTrue(r["C"])
            for solution in r["solutions"]:
                self.assertTrue(w.within(solution))
            for candidate in r["paths"]:
                self.assertTrue(w.check(candidate["path"], 0.01))
                self.assertTrue(w.endpoint(candidate["path"][-1], task.target(cm)))
            self.assertFalse(evaluate(task, (130, 0, 3.5))["A"])

    @skipUnless(os.getenv("TRON2_REACH_LIB"), "Requires native library")
    def test_native_wrist_against_mink(self):
        from tron2_pose_studio.reach.native import Kernel
        from tron2_pose_studio.reach.seeds import Solver

        for side, y in [("left", 10), ("right", -10)]:
            task = replace(self.task, side=side)
            ref = Solver(task)
            fast = Solver(task)
            fast.kernel = fast.world.kernel = Kernel(fast)
            bad = task.start.copy()
            bad[5:] = np.deg2rad([30, 80])
            self.assertFalse(fast.world.check([task.start, bad]))
            for cm in [(40, y, 3.5), (30, 0, 3.5), (27, 3 * y, 3.5), (40, y, 12)]:
                point = task.target(cm)
                original = list(ref.checked(point, []))
                native = list(fast.checked(point, [bad]))
                for q, ok in native:
                    self.assertTrue(ref.world.endpoint(q, point))
                    self.assertEqual(ok, ref.world.valid(q))
                for q, ok in original:
                    self.assertTrue(
                        any(np.max(abs(q - r)) < np.deg2rad(0.5) and ok == passed for r, passed in native)
                    )


@skipUnless(find_spec("ruckig") and find_spec("ompl") and assets.CACHE.is_dir(), "Requires model and reach")
class QuickPoseTests(TestCase):
    def test_clear_shortcut_cannot_replace_pendant_stages(self):
        from threading import Event
        from unittest.mock import patch

        from tron2_pose_studio.presets import Pose
        from tron2_pose_studio.station.dual import PairWorld
        from tron2_pose_studio.station.quick_poses import GOALS, SPREAD, prepare_preset, preset_plan
        from tron2_pose_studio.station.web_motion import PathJob

        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        base = replace(Scene.load(args.collision_xml, cal), edge=0.71, openings=(94, 94))
        for name, other in (("park", "prepare"), ("prepare", "park")):
            scene = replace(base, start=(*GOALS[other], 0.25, 0.06))
            pose = Pose(scene.start, scene.openings)
            world = PairWorld(Task(scene, limits=CURRENT))
            self.assertTrue(world.check_contacts(scene.start[:14], GOALS[name], 0.005))
            plan, details = preset_plan(scene, name, 50, 42, Event())
            self.assertEqual(details["segments"], 2)
            self.assertEqual(PathJob(plan, scene, details["seconds"]).method, "ServoJ")
            np.testing.assert_array_equal(plan["waypoints"][1], SPREAD)
            rows, _ = prepare_preset(plan, scene, pose)
            self.assertTrue(np.any(np.all(rows[:, :14] == SPREAD, axis=1)))
            shortcut = dict(plan, waypoints=plan["waypoints"][::2])
            with self.assertRaisesRegex(ValueError, "Missing preset stage"):
                PathJob(shortcut, scene, None).direct_target(pose)
            with self.assertRaisesRegex(ValueError, "Missing preset stage"):
                prepare_preset(shortcut, scene, pose)
            with patch.object(
                PairWorld, "check_contacts", side_effect=lambda a, b, step: not np.array_equal(b, SPREAD)
            ):
                with self.assertRaisesRegex(ValueError, "Goal collision"):
                    preset_plan(scene, name, 50, 42, Event())
            resumed = replace(scene, start=(*SPREAD, *scene.start[14:]))
            plan, _ = preset_plan(resumed, name, 50, 42, Event())
            np.testing.assert_array_equal(plan["waypoints"], [SPREAD, GOALS[name]])

    def test_both_arm_goals_with_fixed_head_and_grippers(self):
        from threading import Event

        from tron2_pose_studio.presets import Pose
        from tron2_pose_studio.station.quick_poses import GOALS, prepare_preset, preset_plan

        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        scene = replace(
            Scene.load(args.collision_xml, cal), start=(*READY[:14], 0.25, 0.06), openings=(0.0, 0.0)
        )
        self.assertEqual(set(GOALS), {"park", "prepare"})
        for name in ("park", "prepare"):
            plan, details = preset_plan(scene, name, 50, 42, Event())
            commands, stats = prepare_preset(plan, scene, Pose(scene.start, scene.openings))
            self.assertEqual(details["side"], "both")
            self.assertEqual(stats["frames"], len(commands))
            np.testing.assert_allclose(commands[0], scene.start, atol=1e-8)
            np.testing.assert_allclose(commands[-1, :14], GOALS[name], atol=1e-8)
            self.assertTrue(np.all(commands[:, 14:] == scene.start[14:]))
            scene = replace(scene, start=tuple(commands[-1]))
