"""Public entry points and source isolation. Never contact a robot or an SSH peer."""

import sys
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from tron2_pose_studio.cli import parse_options, studio_main
from tron2_pose_studio.reach.world import Scene
from tron2_pose_studio.station.sources import Sources


class PublicStart(TestCase):
    def options(self, *args):
        with patch.object(sys, "argv", ["tron2-studio", *args]), patch(
            "tron2_pose_studio.cli.main", side_effect=parse_options
        ):
            return studio_main()

    def test_empty_workspace_and_unavailable_sources(self):
        with patch.dict("os.environ", {"TRON2_ROBOT_HOST": "ignored", "TRON2_ROBOT_ID": "ignored"}):
            args = self.options()
        self.assertTrue(args.offline and args.studio and args.reach)
        self.assertFalse(args.enable_motion or args.connect)
        sources = Sources(self.options("--studio-sources"), Scene("robot", "arm", ()), Mock())
        for source in ["robot", "startSim", "sim"]:
            with self.assertRaises(ValueError):
                sources.switch(SimpleNamespace(), source, "a")
        self.assertEqual(sources.current, "none")

    def test_robot_without_camera_or_sim(self):
        args = self.options("--studio-sources", "--read-only", "--robot-id",
                            "DACH_TRON2A_EXAMPLE", "--robot-host", "robot.invalid")
        sources = Sources(args, Scene("robot", "arm", ()), Mock())
        self.assertTrue(sources.has_robot)
        self.assertFalse(sources.has_sim or sources.has_camera or args.enable_motion)

    def test_sim_without_hardware_and_with_a_different_id(self):
        args = self.options("--studio-sources", "--isaac-host", "sim.invalid",
                            "--isaac-root", "/srv/dojo", "--bundle", "test.json",
                            "--calibration-root", ".", "--robot-id", "DACH_TRON2A_SIM")
        self.assertTrue(args.offline and args.isaac_host)
        self.assertFalse(args.robot_host or args.enable_motion)

    def test_offline_planner_is_independent(self):
        args = self.options("--planner-host", "example.invalid", "--planner-root", "/sim")
        self.assertTrue(args.offline)
        self.assertIsNone(args.isaac_host)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.options("--planner-host", "example.invalid")

    def test_hardware_needs_explicit_mode(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.options("--studio-sources", "--robot-host", "robot.invalid", "--robot-id", "DACH_TRON2A_SIM")
