import json
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from tron2_pose_studio.client import Tron2JointLimitRejection, Tron2MotionRejection, Tron2OfficialClient


class ProtocolTest(TestCase):
    def setUp(self):
        self.c = Tron2OfficialClient("controller.invalid", 5000, "test", timeout_sec=0.01)
        self.c._ws = Mock()
        self.c.controller_version=(2,4,7)

    def test_round_trip_filters_unmatched_packets(self):
        def send(raw):
            request = json.loads(raw)
            self.assertEqual(request["title"], "request_get_joint_state")
            msg = dict(request, title="response_get_joint_state", data={"q": list(range(16))})
            self.c._ws.recv.side_effect = [
                "bad",
                json.dumps(dict(msg, guid="wrong")),
                json.dumps(msg),
                json.dumps(dict(msg, accid="other", data={})),
                "",
            ]
            self.c._recv_loop()

        self.c._ws.send.side_effect = send
        np.testing.assert_equal(self.c.get_joint_state(), np.arange(16))
        self.assertFalse(self.c._responses or self.c._pending_requests)

    def test_timeout_cleans_pending(self):
        with self.assertRaises(TimeoutError):
            self.c.get_joint_state()
        self.assertFalse(self.c._responses or self.c._pending_requests)

    def test_controller_limit_and_generic_rejection(self):
        self.c.request = Mock(
            return_value={"data": {"result": "failed", "message": "WARN: moveJ joint[12] out of range"}}
        )
        with self.assertRaises(Tron2JointLimitRejection) as error:
            self.c.move_j([0] * 14)
        self.assertEqual(error.exception.joint_index, 12)
        self.c.request.return_value = {"data": {"result": "failed", "message": "busy"}}
        with self.assertRaises(Tron2MotionRejection):
            self.c.move_h([0.1, 0.2])

    def test_malformed_feedback(self):
        self.c.request = Mock(return_value={"data": {"q": [float("nan")] * 16}})
        with self.assertRaises(RuntimeError):
            self.c.get_joint_state()
        self.c.request.return_value = {
            "data": {
                f"{side}_{k}": [0] * n
                for side in ("left", "right")
                for k, n in (("position", 3), ("quat", 4))
            }
        }
        with self.assertRaises(ValueError):
            self.c.get_move_pose()

    def test_invalid_commands_never_reach_socket(self):
        for action, args in (
            (self.c.move_j, ([0] * 14, 0)),
            (self.c.move_j, ([np.nan] * 14,)),
            (self.c.move_h, ([0, np.inf],)),
            (self.c.set_grippers, (10, 101)),
        ):
            with self.assertRaises(ValueError):
                action(*args)
        self.c._ws.send.assert_not_called()
