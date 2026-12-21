"""Behavioral regression tests. No Isaac, robot, firmware or Unicorn required."""

import os
import sys
import unittest
from unittest.mock import patch

from env.robot_manager.robot_config.tron2_gripper import drive_from_opening as rad
from env.robot_manager.tron2_grip import ModelPair, make_gripper_pair


class GripperModelTests(unittest.TestCase):
    def test_default_has_no_firmware_dependency(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"env.robot_manager.tron2_fingers": None, "unicorn": None}
        ):
            self.assertIsInstance(make_gripper_pair(), ModelPair)
            os.environ["TRON2_GRIPPER_BACKEND"] = "unknown"
            with self.assertRaisesRegex(ValueError, "unknown"):
                make_gripper_pair()

    def test_force_change_in_contact_and_open(self):
        for hz in (2400, 2500, 4800):
            with self.subTest(hz=hz):
                pair = ModelPair(hz)
                pair.command(0, 0, 50, 20)
                pair.command(1, 50)
                for _ in range(round(0.2 * hz)):
                    pair.command(0, 0, 50, 20)
                    efforts = pair.finish(pair.begin([rad(.5), rad(.5)]))
                self.assertEqual(efforts, (-.5, 0.))
                self.assertFalse(pair.moving)
                for force, expected in [(35, -.875), (50, -1.25), (100, -2.), (0, -.5)]:
                    pair.command(0, 0, 50, force)
                    self.assertEqual(pair.advance([rad(.5)] * 2), (expected, 0.))
                pair.command(0, 95)
                self.assertTrue(pair.moving)
                self.assertGreater(pair.advance([rad(.5)] * 2)[0], 0.)

    def test_blocked_only_in_closing_direction(self):
        pair = ModelPair()
        pair.command(0, 0, 50, 20)
        pair.command(1, 100, 50, 20)
        for i in range(600):
            # The tiny fluctuations represent solver noise, not net movement.
            measured = rad(.5 + (i % 2) * .000002)
            left, right = pair.advance([measured, measured])
            if i == 24:
                self.assertEqual((left, right), (-2., 2.))
        self.assertEqual((left, right), (-.5, 2.))
        self.assertFalse(pair.moving)

    def test_mid_motion_reversal_and_independent_policy_settings(self):
        pair = ModelPair()
        pair.command(0, 0, 65, 35)
        pair.command(1, 100, 10, 75)
        pair.policy((rad(.9), rad(.1)))
        self.assertEqual(pair.commands, [(90, 65, 35), (10, 10, 75)])
        for i in range(200):
            a, b = pair.advance([rad(.4 + i * .0003), rad(.7 - i * .0003)])
        self.assertGreater(a, 0.)
        self.assertLess(b, 0.)
        pair.policy((rad(0.), rad(1.)))
        a, b = pair.advance([rad(.46), rad(.64)])
        self.assertLess(a, 0.)
        self.assertGreater(b, 0.)
        self.assertEqual(pair.commands, [(0, 65, 35), (100, 10, 75)])

    def test_close_lost_contact_and_reach_stop(self):
        pair = ModelPair()
        pair.command(0, 0, 50, 20)
        pair.command(1, 100)
        for _ in range(500):
            pair.advance([rad(.4), rad(.95)])
        # A falling object must not leave the fingers latched in place.
        for i in range(1, 401):
            pair.advance([rad(.4 - i * .001), rad(.95)])
        for _ in range(500):
            result = pair.advance([rad(0.), rad(.95)])
        self.assertEqual(result, (0., 0.))
        self.assertFalse(pair.moving)

    def test_invalid_inputs(self):
        pair = ModelPair()
        with self.assertRaises(RuntimeError):
            pair.advance([0., 0.])
        for args in [(2, 20), (0, -1), (0, 20, 101), (1, 20, 35, float("nan"))]:
            with self.assertRaises(ValueError):
                pair.command(*args)
