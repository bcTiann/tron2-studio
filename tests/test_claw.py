"""Run the Studio's native claw dispatch with a fake SDK and deterministic time."""

from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from tron2_pose_studio import studio


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def is_set(self):
        return False

    def wait(self, duration):
        self.now += duration


class MockClient:
    def __init__(
        self, clock, starting, motion, *, right_starting=9, right_motion=None, stamp=None, rejection=None
    ):
        self.clock = clock
        self.starting = starting
        self.motion = motion
        self.right_starting = right_starting
        self.right_motion = right_motion
        self.stamp = stamp
        self.rejection = rejection
        self.requests = []
        self.commands = []

    def request(self, title, data, *, timeout_sec):
        self.requests.append((title, data, timeout_sec))
        opening = self.motion(self.clock.now) if self.commands else self.starting
        right = (
            self.right_motion(self.clock.now) if self.commands and self.right_motion else self.right_starting
        )
        stamp = self.stamp(self.clock.now) if self.commands and self.stamp is not None else len(self.requests)
        return {
            "data": {"result": "success", "left_opening": opening, "right_opening": right, "timestamp": stamp}
        }

    def set_grippers(self, left, right):
        if self.rejection is not None:
            raise self.rejection
        self.commands.append((left, right))


class StudioClawTest(TestCase):
    def setUp(self):
        self.clock = Clock()
        self.studio = studio.Studio.__new__(studio.Studio)
        self.studio.args = SimpleNamespace(read_only=False, offline=False, robot_id="test")
        self.studio.want_connection = True
        self.studio.epoch = 1
        self.studio.stop = self.clock
        self.studio.lock = RLock()
        self.studio.action_status = SimpleNamespace(content="")
        self.published = []
        timer = patch.object(studio, "monotonic", self.clock.monotonic)
        timer.start()
        self.addCleanup(timer.stop)

    def move(self, client, goal, right_goal=9, *, epoch=1):
        pose = studio.Pose.read([0.0] * 16, [goal, right_goal])
        job = studio.Job("claws", (pose,), 3.0, connection_epoch=epoch)
        return self.studio.run_job(client, job, pose, None, self.published.append)

    def test_delayed_start_reaches_target_with_fresh_readback(self):
        def opening(t):
            if t < 0.55:
                return 12
            if t < 0.75:
                return 50
            return 99

        client = MockClient(self.clock, 12, opening)
        result = self.move(client, 100)
        self.assertIn("到达目标", result)
        self.assertIn("实测 99.0%", result)
        self.assertGreaterEqual(self.clock.now, 0.75)
        self.assertEqual(client.commands, [(100, 9)])
        self.assertEqual([packet["left_opening"] for packet in self.published[-2:]], [50, 99])

    def test_close_can_settle_short_of_target_after_motion(self):
        def opening(t):
            if t < 0.1:
                return 100
            if t < 0.2:
                return 80
            return {2: 52, 3: 50, 4: 50.6}.get(round(10 * t), 50.9)

        client = MockClient(self.clock, 100, opening)
        result = self.move(client, 0)
        self.assertIn("开度已稳定", result)
        self.assertIn("实测 50.9%", result)
        self.assertNotIn("到达目标", result.splitlines()[0])
        self.assertGreaterEqual(self.clock.now, 0.6)

    def test_stationary_left_timeout_does_not_block_right(self):
        def right_opening(t):
            return 94 if t < 0.25 else 0

        client = MockClient(self.clock, 94, lambda _: 94, right_starting=94, right_motion=right_opening)
        result = self.move(client, 100, right_goal=0)
        left, right = result.splitlines()
        for value in ("左夹爪", "请求 100%", "实测 94.0%", "未在时限"):
            self.assertIn(value, left)
        for value in ("右夹爪", "请求 0%", "实测 0.0%", "到达目标"):
            self.assertIn(value, right)
        self.assertEqual(client.commands, [(100, 0)])
        self.assertAlmostEqual(self.clock.now, 2.5)
        self.assertTrue(
            all(title == studio.CLAW_STATE_REQUEST and data == {} for title, data, _ in client.requests)
        )
        self.assertTrue(all(0 < timeout <= 0.25 for _, _, timeout in client.requests))
        self.assertLess(client.requests[-1][2], 0.25)

    def test_repeated_native_stamp_cannot_extend_plateau(self):
        client = MockClient(self.clock, 100, lambda _: 50, stamp=lambda _: 8)
        left = self.move(client, 0).splitlines()[0]
        self.assertIn("实测 50.0%", left)
        self.assertIn("未在时限", left)
        self.assertEqual(len(self.published), 1)
        self.assertAlmostEqual(self.clock.now, 2.5)

    def test_sdk_readback_exception_visible_when_wait_times_out(self):
        def missing(_):
            raise TimeoutError("Native SDK sample 123 timed out")

        client = MockClient(self.clock, 100, missing)
        result = self.move(client, 0)
        self.assertIn("无新开度反馈", result)
        self.assertIn("Native SDK sample 123 timed out", result)
        self.assertEqual(self.published, [])

    def test_native_rejection_is_preserved(self):
        rejection = studio.Tron2MotionRejection(
            "Gripper", {"result": "failed", "message": "OEM refused this opening"}
        )
        client = MockClient(self.clock, 100, lambda _: 50, rejection=rejection)
        with self.assertRaises(studio.Tron2MotionRejection) as caught:
            self.move(client, 0)
        self.assertIs(caught.exception, rejection)
        self.assertEqual(len(client.requests), 1)

    def test_changed_connection_emits_no_claw_command(self):
        client = MockClient(self.clock, 94, lambda _: 0)
        with self.assertRaises(studio.JobStopped):
            self.move(client, 0, epoch=0)
        self.assertEqual(client.commands, [])

    def test_claw_slider_callback_preserves_both_changed_handles(self):
        self.studio.ghost = studio.Pose.read([0.0] * 16, [10, 20])
        self.studio.claws = [SimpleNamespace(value=40), SimpleNamespace(value=60)]
        self.studio.set_ghost = Mock()
        event = SimpleNamespace(client_id=1, target=self.studio.claws[0])

        self.studio.edit_ghost(event, 0, claw=True)

        expected = studio.Pose.read(self.studio.ghost.q, [40, 60])
        self.studio.set_ghost.assert_called_once_with(expected)

    def test_official_sdk_sends_both_claws_in_one_payload(self):
        client = studio.Tron2OfficialClient.__new__(studio.Tron2OfficialClient)
        client.request = Mock(return_value={"data": {"result": "success"}})
        client.set_grippers(0, 100)
        client.request.assert_called_once_with(
            "request_set_limx_2fclaw_cmd",
            {
                "left_opening": 0,
                "left_speed": 50,
                "left_force": 50,
                "right_opening": 100,
                "right_speed": 50,
                "right_force": 50,
            },
        )
