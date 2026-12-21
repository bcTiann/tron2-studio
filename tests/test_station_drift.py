"""Invariant contacts in Isaac single-arm planning, from a Stack Bowls start."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import MAX_JAW_OVERLAP_M, Scene, Task, World
from tron2_pose_studio.station.dual import PairWorld
from tron2_pose_studio.station.isaac import stack_blocks_scene


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "requires cached model and planning")
class InvariantContactTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        q = np.deg2rad([
            18.147235, 34.147111, -14.513252, -97.840547, 32.437470, -4.354814, 19.154381,
            -6.574812, 7.591914, 46.563715, -95.179854, -24.591323, 33.743255, -51.740995,
            56.080641, 0.000189,
        ])
        scene = replace(stack_blocks_scene(Scene.load(args.collision_xml, cal)),
                        start=tuple(q), openings=(99, 99))
        cls.task = Task(scene, side="left", limits=CURRENT, jaw_overlap_m=MAX_JAW_OVERLAP_M,
                        sim_single_arm=True)

    def test_fixed_contact_does_not_block_other_arm(self):
        t = self.task
        (contact,) = t.stationary_contacts
        self.assertEqual(set(contact[:2]), {"base_2_Link", "wrist_yaw_R_Link"})
        self.assertAlmostEqual(contact[2] * 1000, 0.189, places=2)
        w = World(t)
        self.assertTrue(w.valid(t.start))
        self.assertTrue(w.check([t.start, t.start + 0.001], 0.001))

    def test_no_exemption_for_active_arm_dual_or_default(self):
        t = self.task
        World(t)  # Populate the filtered model cache first.
        for task in (replace(t, side="right"), replace(t, sim_single_arm=False)):
            self.assertFalse(task.stationary_contacts)
            w = World(task)
            self.assertFalse(w.valid(task.start))
            self.assertIn("wrist_yaw_R_Link", w.failure)
        self.assertFalse(PairWorld(t).valid(np.array(t.scene.start[:14])))
