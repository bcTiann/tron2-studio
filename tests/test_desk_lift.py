"""Preset recovery against OEM geometry, with no connection or hardware commands."""

from dataclasses import replace
from importlib.util import find_spec
from threading import Event
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task
from tron2_pose_studio.station.desk_lift import check_lift, contacts, depth, lift_path

if find_spec("ompl"):
    from tron2_pose_studio.station.dual import PairWorld
    from tron2_pose_studio.station.quick_poses import GOALS, SPREAD, prepare_preset, preset_plan

# Rounded feedback reproducing the left jaw resting ~5.95 mm inside the model desk.
TOUCH = (
    -0.9145, -0.1003, -0.9567, -0.1714, 1.0011, 0.2627, 0.0346,
    0.0066, -0.2673, 0.0222, -1.5539, -0.2537, -0.0188, 0.0668,
    1.0386, 0.0711,
)


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires local model and reach")
class DeskLiftTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.scene = replace(Scene.load(args.collision_xml, cal), start=TOUCH, openings=(94, 94))

    def setUp(self):
        self.world = PairWorld(Task(self.scene, limits=CURRENT))
        self.start = np.array(TOUCH[:14])

    def test_prepare_and_park_from_contact(self):
        w = self.world
        self.assertFalse(w.valid(self.start))
        self.assertIn("grasper_L_jaw_left_Link", w.failure)
        for name in GOALS:
            with self.subTest(name=name):
                plan, _ = preset_plan(self.scene, name, 50, 42, Event())
                self.assertEqual(plan["lift_segments"], 1)
                self.assertGreater(len(plan["waypoints"]), 2)
                clear = np.array(plan["waypoints"][1])
                np.testing.assert_array_equal(clear[7:], self.start[7:])
                self.assertTrue(w.valid(clear))
                cmd, _ = prepare_preset(plan, self.scene, Pose(TOUCH, (94, 94)))
                if name == "park":
                    retract = clear.copy()
                    retract[0] -= 0.30
                    retract[3] = -0.8
                    stop = np.flatnonzero(np.all(cmd[:, :14] == retract, axis=1))[0]
                    spread = np.flatnonzero(np.all(cmd[:, :14] == SPREAD, axis=1))[0]
                    self.assertLess(stop, spread)
                np.testing.assert_allclose(cmd[0], TOUCH)
                np.testing.assert_allclose(cmd[-1, :14], GOALS[name], atol=1e-8)
                self.assertTrue(np.all(cmd[:, 14:] == TOUCH[14:]))
                self.assertFalse(w.valid(self.start))  # Normal planning stays strict.

    def test_must_exit_without_deepening_or_reentry(self):
        w, q, h = self.world, self.start, self.scene.height
        clear = lift_path(w, q, h)[-1]
        for trace in ([q, q], [q, q - (clear - q) / 10, clear], [q, clear, q, clear], [clear, q]):
            with self.assertRaises(ValueError):
                check_lift(w, trace, h)

    def test_depth_uses_top_plane_and_excludes_non_jaw_contacts(self):
        w, q, h = self.world, self.start, self.scene.height
        g, = contacts(w, q)
        z = h - depth(w, g, h)
        self.assertAlmostEqual(h - z, 0.00595, places=4)
        self.assertAlmostEqual(depth(w, g, z + 0.05999), 0.05999)
        with self.assertRaises(ValueError):
            depth(w, g, z + 0.06001)
        raised = replace(self.scene, height=h + 0.05)
        with self.assertRaisesRegex(ValueError, "grasper_base"):
            lift_path(PairWorld(Task(raised, limits=CURRENT)), q, raised.height)

    def test_two_jaws_and_longer_lift(self):
        scene = replace(self.scene, height=self.scene.height + 0.03)
        w = PairWorld(Task(scene, limits=CURRENT))
        self.assertEqual(len(contacts(w, self.start)), 2)
        path = lift_path(w, self.start, scene.height)
        self.assertGreater(len(path), 2)
        self.assertTrue(w.valid(path[-1]))

    def test_lift_near_coupled_wrist_limit(self):
        # A vertical lift with independent joint bounds alone exceeds the
        # wrist budget. A different shoulder/elbow solution clears the desk.
        start = (-0.5015, 0.9747, -0.9611, -1.3834, -0.2917, 0.4233, -1.111, *TOUCH[7:])
        scene = replace(self.scene, start=start)
        w = PairWorld(Task(scene, limits=CURRENT))
        self.assertTrue(w.within(start[:14]))
        self.assertTrue(contacts(w, np.array(start[:14])))
        path = np.asarray(lift_path(w, np.array(start[:14]), scene.height))
        self.assertGreater(len(path), 1)
        self.assertTrue(w.within(path).all())
        np.testing.assert_array_equal(path[:, 7:], np.tile(start[7:14], (len(path), 1)))
        self.assertTrue(w.valid(path[-1]))
        check_lift(w, path, scene.height)
