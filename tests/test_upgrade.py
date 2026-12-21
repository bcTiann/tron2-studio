"""No network. Replay SDK packets with deliberately different head angles."""

import json
from contextlib import redirect_stderr
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

from tron2_pose_studio.cli import parse_options
from tron2_pose_studio.client import (
    PROTOCOL_JOINT_NAMES,
    Tron2MotionRejection,
    Tron2OfficialClient,
    joint_values,
    version_tuple,
)
from tron2_pose_studio.reach.feedback import from_record, read_snapshot
from tron2_pose_studio.studio import ReadOnlyClient


def recording():
    return {
        "sn": "DACH_TRON2A_TEST",
        "software_version": "robot-tron2-r-2.8.7.20261208101919",
        "observed_at": "2026-12-14T12:00:00+08:00",
        "get_joint_state": {
            "result": "success",
            "names": [],
            "timestamp": 1.0,
            "q": [0.0] * 14 + [0.1, -0.2],
        },
        "get_limx_2fclaw_state": {
            "result": "success",
            "left_opening": 10,
            "right_opening": 20,
            "timestamp": 1.0,
        },
        "get_move_pose": {"result": "fail_no_data"},
    }


class SDKTests(TestCase):
    def setUp(self):
        self.c = Tron2OfficialClient("controller.invalid", 5000, "DACH_TRON2A_TEST", timeout_sec=0.01)
        self.c._ws = Mock()

    def test_state_order_independent_of_head_command(self):
        j = recording()["get_joint_state"]
        self.assertEqual(joint_values(j).tolist()[-2:], [0.1, -0.2])
        j["names"] = list(PROTOCOL_JOINT_NAMES)
        j["names"][-2:] = j["names"][-2:][::-1]
        self.assertEqual(joint_values(j).tolist()[-2:], [-0.2, 0.1])
        j["names"][-2] = j["names"][-1]
        with self.assertRaises(RuntimeError):
            joint_values(j)
        j.update(result="fail_no_data", names=[])
        with self.assertRaises(RuntimeError):
            joint_values(j)

    def test_moveh_boundary(self):
        for fw, wire in (
            ("2.4.7", [0.1, -0.2]),
            ("2.7.2", [0.1, -0.2]),
            ("2.7.3", [-0.2, 0.1]),
            (recording()["software_version"], [-0.2, 0.1]),
        ):
            self.c.controller_version = version_tuple(fw)
            self.assertEqual(self.c.head_command([0.1, -0.2]), wire)

    def test_unknown_version_blocked(self):
        with self.assertRaises(RuntimeError):
            self.c.move_h([0.1, -0.2])
        self.c._ws.send.assert_not_called()

    def test_version_identification(self):
        self.c._ws.recv.side_effect = [
            json.dumps(
                {
                    "title": "notify_robot_info",
                    "accid": self.c.accid,
                    "data": {"sw_version": recording()["software_version"]},
                }
            ),
            "",
        ]
        self.c._recv_loop()
        self.assertEqual(self.c.wait_controller_version(), (2, 8, 7))

    def send_head(self, terminal):
        self.c.controller_version = (2, 8, 7)

        def send(raw):
            msg = json.loads(raw)
            self.assertEqual(msg["title"], "request_moveh")
            self.assertEqual(msg["data"]["joint"], [-0.2, 0.1])
            ack = dict(msg, title="response_moveh", data={"result": "accepted", "time": 0.5})
            done = dict(msg, title="notify_moveh_result", data={"result": terminal})
            packets = [ack, dict(done, accid="other"), dict(done, guid="other")]
            if terminal:
                packets.append(done)
            self.c._ws.recv.side_effect = [*map(json.dumps, packets), ""]
            self.c._recv_loop()

        self.c._ws.send.side_effect = send
        return self.c.move_h([0.1, -0.2])

    def test_accepted_and_completed(self):
        self.assertEqual(self.send_head("success")["result"], "success")
        self.assertFalse(self.c._head_results or self.c._pending_requests)

    def test_accepted_then_preempted(self):
        with self.assertRaises(Tron2MotionRejection):
            self.send_head("preempted")

    def test_accepted_without_correlated_completion(self):
        with self.assertRaises(TimeoutError):
            self.send_head(None)
        self.assertFalse(self.c._head_results or self.c._pending_requests)


class SnapshotTests(TestCase):
    def test_record(self):
        row = recording()
        snap = from_record(row, row["sn"])
        self.assertEqual(snap.pose.q[-2:], (0.1, -0.2))
        self.assertFalse(snap.tcp_available or snap.named)
        self.assertEqual(snap.pose.claws, (10.0, 20.0))
        self.assertEqual(snap.firmware, "2.8.7")
        with self.assertRaises(ValueError):
            from_record(row, "other")
        row["get_limx_2fclaw_state"]["left_opening"] = None
        with self.assertRaises(ValueError):
            from_record(row, row["sn"])

    def test_read_only_mode_is_explicit(self):
        device = ["--robot-id", "DACH_TRON2A_TEST", "--robot-host", "controller.invalid"]
        args = parse_options(["--reach", "--read-only", *device])
        self.assertTrue(args.read_only)
        self.assertFalse(args.connect or args.offline)
        with redirect_stderr(StringIO()):
            for flags in (
                ["--enable-motion"],
                [],
                ["--read-only", "--camera-host", "other"],
                ["--read-only", "--reach-snapshot", "foo"],
            ):
                with self.assertRaises(SystemExit):
                    parse_options(["--reach", *flags, *device])

    @patch("tron2_pose_studio.reach.feedback.sleep")
    def test_read_pair(self, _):
        row = recording()
        client = Mock(spec=ReadOnlyClient)
        client.accid = row["sn"]
        client.wait_controller_version.return_value = (2, 8, 7)

        def pair(jstamp, cstamp, delta=0.0):
            joint = dict(row["get_joint_state"], timestamp=jstamp)
            joint["q"] = [delta] + joint["q"][1:]
            claw = dict(row["get_limx_2fclaw_state"], timestamp=cstamp)
            return [{"data": joint}, {"data": claw}]

        for variant in (pair(2, 1), pair(1, 2), pair(2, 2, 0.02)):
            client.request.side_effect = pair(1, 1) + variant
            with self.assertRaises(ValueError):
                read_snapshot(client)
        client.request.side_effect = pair(1, 1) + pair(2, 2) + [{"data": row["get_move_pose"]}]
        self.assertFalse(read_snapshot(client).tcp_available)
        self.assertEqual(client.close.call_count, 4)
        self.assertEqual(
            {c.args[0] for c in client.request.call_args_list},
            {"request_get_joint_state", "request_get_limx_2fclaw_state", "request_get_move_pose"},
        )
