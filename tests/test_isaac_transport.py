"""The Isaac state channel must survive a video consumer that never reads."""

import json
import queue
import socket
import threading
import unittest
from importlib.util import find_spec

import numpy as np

from tron2_pose_studio.station.isaac import decode_pair, video_command, wire_command


@unittest.skipUnless(find_spec("cv2"), "Requires camera extra")
class Transport(unittest.TestCase):
    def test_key_delta_repeat(self):
        from tron2_pose_studio.station.isaac_worker import encode_view

        color = np.zeros((480, 640, 4), np.uint8)
        z = np.full((480, 640), 0.637, np.float32)
        z[100, 100] = np.nan
        z[:, 300:] = 1.85
        prev = ref = None
        for index, tag in enumerate((b"D", b"X", b"=")):
            if index == 1:
                z[3:6, 5:12] = 0.348
                color[:100, :100, 2] = 122
            pair, prev = encode_view((color, z), prev)
            self.assertEqual(pair[1][:1], tag)
            ref = decode_pair(*pair, ref)
            np.testing.assert_array_equal(ref[1], np.rint(np.nan_to_num(z) * 1000).astype(np.uint16))
            self.assertEqual(pair[0][:1], (b"J", b"T", b"=")[index])
            self.assertLess(np.abs(ref[0].astype(float) - color[:, :, :3]).mean(), 2)
            self.assertGreater(len(ref[2]), 100)
        with self.assertRaises(ValueError):
            decode_pair(*pair)
        with self.assertRaises(ValueError):
            decode_pair(b"=", b"D", ref)

    def test_path_keeps_each_target_at_worker_precision(self):
        from tron2_pose_studio.station.isaac_worker import unpack_rows

        for n in (14, 18):
            rows = np.linspace(-1, 1, 641 * n).reshape(641, n)
            msg = unpack_rows(json.loads(wire_command({"id": 3, "rows": rows})))
            np.testing.assert_array_equal(msg["rows"], rows.astype(np.float32))
            self.assertEqual(msg["id"], 3)
        for msg in ({"id": 4, "rows": []}, {"id": 5, "layout": 0}, {"id": 6, "quick": {"1": 0.1}}):
            self.assertEqual(json.loads(wire_command(msg)), msg)

    def test_separate_ssh(self):
        cmd = video_command("sim", "/tmp/tron2-rgb_123/rgbd")
        self.assertEqual(cmd[cmd.index("-S") + 1], "none")
        with self.assertRaises(ValueError):
            video_command("sim", "/tmp/other/path")

    def test_unread_video_never_blocks_done(self):
        from tron2_pose_studio.station.isaac import receive
        from tron2_pose_studio.station.isaac_worker import transmit

        states, cameras, stop = queue.Queue(), queue.Queue(), threading.Event()
        command = {"q": [0] * 16, "claws": [0, 0], "command": 4, "episode": 0, "moving": True}
        a, b = socket.socketpair()
        with a, b, a.makefile("wb", 0) as output, b.makefile("rb") as channel:
            b.settimeout(3)
            writer = threading.Thread(target=transmit, args=(output, states, cameras, stop), daemon=True)
            writer.start()
            try:
                states.put(command)
                initial, _ = receive(channel)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as video:
                    video.connect(initial["video"])
                    cameras.put(
                        (command, [(np.zeros((480, 640, 4), np.uint8), np.ones((480, 640), np.float32))] * 3)
                    )
                    video.settimeout(3)
                    self.assertTrue(video.recv(1))
                    states.put(dict(command, moving=False))
                    done, payload = receive(channel)
                    self.assertFalse(done["moving"])
                    self.assertFalse(payload)
            finally:
                stop.set()
                writer.join(2)

    def test_reset_restores_drives_and_rechecks_same_layout(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, call, patch

        from tron2_pose_studio.station import isaac_worker as worker

        class Unstable(Exception):
            pass

        bot = Mock()
        env = object()
        q, dq = bot.data.default_joint_pos, bot.data.default_joint_vel
        fake = SimpleNamespace(UnStableError=Unstable)
        with (
            patch.dict("sys.modules", {"utils.cluttered_generator": fake}),
            patch.object(
                worker, "reset_studio_scene", side_effect=[Unstable(), None, Unstable(), Unstable()]
            ) as reset,
        ):
            worker.reset_episode(env, bot, 8)
            self.assertEqual(reset.call_args_list, [call(env, 8)] * 2)
            bot.write_joint_state_to_sim.assert_called_with(q, dq)
            bot.set_joint_position_target.assert_called_with(q)
            bot.set_joint_velocity_target.assert_called_with(dq)
            with self.assertRaises(Unstable):
                worker.reset_episode(env, bot, 9)
            self.assertEqual(reset.call_args_list[-2:], [call(env, 9)] * 2)
