"""Unified mode acceptance without network or hardware."""

import json
import struct
import zlib
from contextlib import redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO, StringIO
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio.cli import parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import Scene, Task, World
from tron2_pose_studio.station.link import Link
from tron2_pose_studio.station.rgbd import LiveRGBD, align, receive
from tron2_pose_studio.station.rgbd_worker import camera_service, sample
from tron2_pose_studio.station.sources import Sources
from tron2_pose_studio.station.target import Target
from tron2_pose_studio.station.workbench import SelfMask, Table, fit_table

ARGS = [
    "--studio",
    "--studio-sources",
    "--robot-id",
    "DACH_TRON2A_EXAMPLE",
    "--robot-host",
    "controller",
    "--camera-host",
    "guest@camera",
    "--isaac-host",
    "simulation",
    "--isaac-root",
    "/lab",
    "--calibration-root",
    ".",
    "--bundle",
    "bundle",
]


class Switching(TestCase):
    def setUp(self):
        scene = Scene("robot", "arm", ())
        self.s = Obj(
            scene=scene,
            teach=False,
            diagnostics=Mock(),
            vision=Mock(),
            link=Mock(owner=None, busy=False, thread=None, latest=None),
            peers={"a": 1, "b": 2},
            access={"a": 1, "b": 2},
            motion=None,
            isaac=None,
            scenery=Mock(),
            target=Target(scene.height),
            partner=None,
            delivered={"a": 124},
            limits=CURRENT,
            invalidate=Mock(),
        )
        self.d = Sources(parse_options([*ARGS, "--read-only"]), scene, Mock())

    def test_requires_explicit_mode(self):
        for extra in [[], ["--offline"], ["--read-only", "--rgbd-profile", "foo"]]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_options([*ARGS, *extra])
        self.assertTrue(parse_options([*ARGS, "--enable-motion"]).enable_motion)

    def test_switch_preserves_base_goal_and_invalidates_old_controls(self):
        d, s = self.d, self.s
        sim = d.sim = Mock(status="live", busy=False)
        t = s.target
        t.retip(63)
        before = t.tcp.copy()
        d.action(s, "a", [0, "source", "sim"])
        self.assertIs(s.isaac, sim)
        self.assertEqual(s.scene.edge, 0.09)
        d.action(s, "b", [1, "source", "robot"])
        self.assertIsNone(s.isaac)
        s.link.connect.assert_called_once()
        s.vision.start_live.assert_called_once()
        self.assertIsNone(s.motion)
        self.assertFalse(s.delivered)
        d.action(s, "b", [1, "motion", ["run", 1]])
        d.action(s, "a", [1, "axes", {"1": 5}])
        s.link.queue_axes.assert_not_called()
        sim.action.assert_not_called()
        d.action(s, "a", [2, "table", [-52, 31, 12]])
        self.assertEqual(s.scene.height, -0.52)
        np.testing.assert_allclose(t.tcp, before)
        self.assertEqual(t.offset, 63)
        ticket = d.ticket
        d.action(s, "a", [2, "table", "toggle"])
        self.assertFalse(s.scene.table_enabled)
        d.fitted(s, ticket, Mock(result=Mock(return_value=Table(-0.5, 0.5))))
        self.assertFalse(s.scene.table_enabled)
        d.action(s, "a", [2, "source", "sim"])
        self.assertTrue(s.scene.table_enabled)
        self.assertEqual(s.scene.table_yaw, 0)
        self.assertIs(s.isaac, sim)
        np.testing.assert_allclose(t.tcp, before)

    def test_old_simulator_frames_and_unregistered_peers(self):
        d, s = self.d, self.s
        d.action(s, "gone", [0, "source", "robot"])
        self.assertEqual(d.current, "none")
        sim = d.sim = Mock()
        self.assertEqual(d.consume(s, [("_sim", (sim, "_camera", None), None)], 0), ([], False))
        sim.pop.assert_called_once()
        s.link.busy = True
        with self.assertRaises(ValueError):
            d.switch(s, "robot", "a")
        s.link.connect.assert_not_called()

    def test_distinct_gripper_words_reach_official_transport(self):
        from tron2_pose_studio.client import Tron2OfficialClient
        client = Tron2OfficialClient.__new__(Tron2OfficialClient)
        client.request = Mock(return_value={"data": {"result": "success"}})
        link = Link(parse_options([*ARGS, "--enable-motion"]), Mock(), Mock())
        self.d.current = "robot"
        self.s.motion = Mock()
        self.s.link = link
        with patch.object(self.d, "control", return_value={"canAdjust": True}):
            self.d.action(self.s, "a", [self.d.generation, "axes",
                          {"2": dict(opening=55, speed=40, force=32)}])
            self.d.action(self.s, "a", [self.d.generation, "axes",
                          {"3": dict(opening=10, speed=70, force=94)}])
        link.flush_axes(client, link.epoch, Pose.read([0] * 16, [0, 0]))
        client.request.assert_called_once_with("request_set_limx_2fclaw_cmd", {
            "left_opening": 55, "left_speed": 40, "left_force": 32,
            "right_opening": 10, "right_speed": 70, "right_force": 94,
        })
        with self.assertRaises(ValueError):
            client.set_gripper("right", 0, force=101)
        self.assertEqual(client.request.call_count, 1)

    def test_coalesced_head_and_claw_commands(self):
        post = Mock()
        link = Link(parse_options([*ARGS, "--enable-motion"]), post, Mock())
        client = Mock()
        pose = Pose.read([0] * 16, [10, 20])
        link.queue_axes(1, {"1": 1.0, "3": 15})
        link.queue_axes(2, {"1": 4.0})
        link.flush_axes(client, link.epoch, pose)
        np.testing.assert_allclose(client.move_h.call_args.args[0], [0, np.deg2rad(4)])
        client.command_grippers.assert_called_once_with({"right": (15, 50, 50)})
        client.move_j.assert_not_called()
        post.assert_called_once_with("_axes", (link.epoch, 2, ""))
        link.queue_axes(3, {"0": 2})
        link.close()
        link.flush_axes(client, link.epoch, pose)
        client.move_h.assert_called_once()


class CameraTests(TestCase):
    def test_latest_packet_only(self):
        post = Mock()
        stream = LiveRGBD("host", None, post, 4)
        stream.publish(1)
        stream.publish(2)
        post.assert_called_once_with("_rgb", 4)
        self.assertEqual(stream.pop()[0], 2)
        stream.close()
        stream.publish(3)
        post.assert_called_once()

    def test_partial_packet_rejects_truncation(self):
        header = json.dumps([{"name": "head", "jpeg": 3, "depth": 0}]).encode()
        packet = struct.pack("!I", len(header)) + header + b"rgb"
        self.assertEqual(receive(BytesIO(packet))["head"][1:], (b"rgb", b""))
        with self.assertRaises(EOFError):
            receive(BytesIO(packet[:-1]))

    def test_no_unsynchronized_joint_geometry(self):
        def header(ns):
            return Obj(stamp=Obj(sec=2, nanosec=ns))

        c = {"rgb": [Obj(header=header(0), data=b"jpg")], "depth": []}
        j = Obj(header=header(150000000), name=["p"], position=[1.2])
        self.assertIsNone(sample("head", c, [j], None))
        j.header = header(50000000)
        meta, data = sample("head", c, [j], None)
        self.assertEqual((data, meta["depth"]), (b"jpg", 0))
        self.assertIsNone(sample("head", c, [j], meta["t"]))

    @patch("tron2_pose_studio.station.rgbd_worker.subprocess")
    def test_only_start_inactive_camera_unit(self, proc):
        proc.check_output.return_value = "active"
        camera_service("top")
        camera_service("unrelated")
        proc.run.assert_not_called()
        proc.check_output.return_value = "inactive"
        camera_service("left")
        self.assertEqual(proc.run.call_args.args[0][-1], "limx-realsense-camera@left.service")
        self.assertIn("start", proc.run.call_args.args[0])

    @skipUnless(find_spec("cv2"), "camera extra")
    def test_z_buffer_and_mm_units(self):
        K = np.eye(3)
        m = {"w": 2, "h": 1, "step": 6, "big": True, "k": K.ravel(), "rot": K.ravel(), "trans": [0, 0, 0]}
        raw = zlib.compress(struct.pack(">HHH", 800, 450, 60000))
        np.testing.assert_allclose(align(m, raw, K, (1, 2)), [[0.8, 0.45]], rtol=1e-6)
        np.testing.assert_allclose(align(m, raw, np.diag([0.2, 1, 1]), (1, 2)), [[0.45, 0]], rtol=1e-6)


class TableTests(TestCase):
    def test_rotated_edge_with_floor_and_noise(self):
        g = np.random.default_rng(7)
        u = g.uniform(0.25, 0.94, 35000)
        v = g.uniform(-0.39, 0.39, len(u))
        angle = 0.19
        c, s = np.cos(angle), np.sin(angle)
        p = np.c_[u * c - v * s, u * s + v * c, g.normal(-0.48, 0.002, len(u))]
        floor = p.copy()
        floor[:, 2] = -1.1
        table = fit_table([p, floor, floor])
        self.assertAlmostEqual(table.height, -0.48, delta=0.003)
        self.assertAlmostEqual(table.edge, 0.25, delta=0.012)
        self.assertAlmostEqual(table.yaw, angle, delta=0.025)
        with self.assertRaises(ValueError):
            fit_table([floor])

    def test_collision_model_and_cache(self):
        from tron2_pose_studio import assets
        from tron2_pose_studio.cli import models
        from tron2_pose_studio.reach.batch import key

        if not assets.CACHE.is_dir():
            self.skipTest("local model required")
        args = parse_options(["--reach", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        scene = Scene.load(args.collision_xml, cal)
        rotated = replace(scene, table_yaw=np.pi / 4)
        off = replace(rotated, table_enabled=False)
        self.assertEqual(len({key(Task(k)) for k in (scene, rotated, off)}), 3)
        m = World(Task(rotated)).m
        np.testing.assert_allclose(m.geom("desk").quat, [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
        self.assertTrue(all(rotated.above_table(20, 20, 1)))
        self.assertFalse(all(off.above_table(20, 20, 1)))
        with self.assertRaises(KeyError):
            World(Task(off)).m.geom("desk")
        mask = SelfMask(scene)
        mask.update(scene.start, scene.openings)
        center, rot, _, _, tree, _ = next(a for a in mask.transforms if a[4] is not None)
        np.testing.assert_array_equal(
            mask.keep(np.vstack([center + rot @ tree.data[0], [4, 4, 4]])), [False, True]
        )

    def test_two_arm_route_keeps_detour_and_head(self):
        from scipy.spatial.transform import Rotation

        from tron2_pose_studio import assets
        from tron2_pose_studio.cli import models
        from tron2_pose_studio.station.diagnostics import review
        from tron2_pose_studio.station.dual import PairWorld
        from tron2_pose_studio.station.quick_poses import prepare_pair_route
        from tron2_pose_studio.station.target import angles
        from tron2_pose_studio.station.timing import parameterize
        from tron2_pose_studio.tcp import SDK_FROM_TOOL

        if not assets.CACHE.is_dir():
            self.skipTest("local model required")
        args = parse_options(["--reach", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        scene = Scene.load(args.collision_xml, cal)
        start = np.array(scene.start[:14])
        path = np.tile(start, (3, 1))
        path[1, 5] += 0.02
        path[2, 12] += 0.02
        task = Task(scene, limits=CURRENT)
        world = PairWorld(task)
        route = parameterize(path, world.check)[0]
        pair = []
        for side, i in [("left", 0), ("right", 7)]:
            t = replace(task, side=side)
            pt, R = World(t).fk(path[-1, i : i + 7])
            t = replace(t, pyr=tuple(angles(Rotation.from_matrix(R) * SDK_FROM_TOOL)))
            pair.append((t, (pt - [0, 0, scene.height]) * 100))
        pose = Pose(scene.start, scene.openings)
        self.assertEqual(review(*pair[0], route, pose, pair), "checked")
        plan = {"waypoints": path, "mode": route.mode, "q": scene.start, "percent": 50}
        commands, _ = prepare_pair_route(plan, scene, pose)
        self.assertGreater(commands[:, 5].max() - start[5], 0.012)
        np.testing.assert_allclose(commands[-1, :14], path[-1], atol=1e-7)
        np.testing.assert_allclose(commands[:, 14:], np.tile(pose.q[14:], (len(commands), 1)))
        plan["mode"] = "invalid"
        with self.assertRaises(ValueError):
            prepare_pair_route(plan, scene, pose)
