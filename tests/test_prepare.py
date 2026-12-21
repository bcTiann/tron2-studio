"""Exercise the Pose Studio's own prepare workflow without opening an SDK connection."""

from queue import Empty, SimpleQueue
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from tron2_pose_studio import studio


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def is_set(self):
        return False

    def wait(self, duration):
        self.now += duration


class _FakeSDK:
    def __init__(self, clock, actual, *, stuck=False, tcp_x=(0.0, 0.0), tcp_z=(-0.4, -0.4)):
        self.clock = clock
        self.actual = actual
        self.stuck = stuck
        self.tcp_x = tcp_x
        self.tcp_z = tcp_z
        self.moves = []
        self.pending = None

    def get_move_pose(self):
        return SimpleNamespace(
            left_pos=np.array([self.tcp_x[0], 0.20, self.tcp_z[0]]),
            right_pos=np.array([self.tcp_x[1], -0.20, self.tcp_z[1]]),
        )

    def move_j(self, q, *, duration_sec):
        if self.pending is not None:
            raise AssertionError("Next MoveJ sent before previous goal was observed")
        goal = tuple(q)
        self.moves.append((self.clock.now, goal, duration_sec))
        if not self.stuck:
            # Simulate fresh SDK feedback reaching the goal slightly after interpolation.
            self.pending = (self.clock.now + duration_sec + 0.25, goal)

    def sample(self):
        if self.pending is not None:
            reached_at, goal = self.pending
            if self.clock.now >= reached_at:
                self.actual = studio.Pose.read((*goal, *self.actual.q[14:]), self.actual.claws)
                self.pending = None
        return self.actual


def _pose(q14):
    return studio.Pose.read((*q14, 0.3, -0.2), (30, 40))


_BENT = np.deg2rad(
    [
        -18,
        16,
        30,
        -42,
        0,
        0,
        0,
        -18,
        -16,
        -30,
        -42,
        0,
        0,
        0,
    ]
)
_HANGING = np.deg2rad(
    [
        -2,
        8,
        48,
        -4,
        0,
        0,
        0,
        -2,
        -8,
        -48,
        -4,
        0,
        0,
        0,
    ]
)


class StudioPrepareTest(TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.app = studio.Studio.__new__(studio.Studio)
        self.app.args = SimpleNamespace(read_only=False, offline=False, robot_id="test")
        self.app.want_connection = True
        self.app.epoch = 7
        self.app.stop = self.clock
        self.app.lock = RLock()
        self.app.live_tcp = _FakeSDK(self.clock, None).get_move_pose()
        self.app.live = _pose(studio.PARK_RAD)
        self.app.ghost = self.app.live
        self.app.moving = False
        self.app.jobs = SimpleQueue()
        self.app.action_status = SimpleNamespace(content="")
        self.app.update_buttons = Mock()
        self.app.revision = 0
        self.app.pending_ik = False
        self.app.duration = SimpleNamespace(value=3)
        self.app.selected = SimpleNamespace(value=studio.OPENPI)
        self.app.ik = Mock()
        self.event = MagicMock()

        timer = patch.object(studio, "monotonic", self.clock.monotonic)
        timer.start()
        self.addCleanup(timer.stop)

    def _confirm(self, name):
        self.event.reset_mock()
        self.app.confirm(self.event, "path", prepare_name=name)
        if self.event.client.gui.add_modal.called:
            self.assertTrue(self.app.jobs.empty())
            submit = self.event.client.gui.add_button.return_value.on_click.call_args.args[0]
            submit(None)

    def _queue(self, name):
        self._confirm(name)
        return self.app.jobs.get_nowait()

    def _run(self, job, sdk):
        publish_claws = Mock(side_effect=AssertionError("Prepare must not change the grippers"))
        self.app.run_job(sdk, job, sdk.actual, sdk.sample, publish_claws)
        publish_claws.assert_not_called()

    def test_openpi_confirmation_queues_only_one_job_and_waits_for_readback_between_moves(self):
        path = studio.PREPARE_PATHS[studio.OPENPI]
        self._confirm(studio.OPENPI)
        self._confirm(studio.OPENPI)
        job = self.app.jobs.get_nowait()
        self.assertIs(job.prepare, path)
        self.assertEqual(job.connection_epoch, self.app.epoch)
        self.assertTrue(self.app.moving)
        with self.assertRaises(Empty):
            self.app.jobs.get_nowait()

        sdk = _FakeSDK(self.clock, self.app.live)
        self._run(job, sdk)
        self.assertEqual(len(sdk.moves), 2)
        self.assertEqual(tuple(duration for _, _, duration in sdk.moves), tuple(path.durations))
        np.testing.assert_allclose([goal for _, goal, _ in sdk.moves], path.arms[1:])
        self.assertGreaterEqual(sdk.moves[1][0], sdk.moves[0][2] + 0.25)
        self.assertEqual(sdk.actual.q[14:], self.app.live.q[14:])
        self.assertEqual(sdk.actual.claws, self.app.live.claws)

    def test_only_oem_and_parking_paths_are_available(self):
        self.assertEqual(set(studio.PREPARE_PATHS), {studio.OPENPI, studio.PARK})

    def test_resume_at_matched_openpi_intermediate_sends_only_the_final_move(self):
        path = studio.PREPARE_PATHS[studio.OPENPI]
        self.app.live = _pose(path.arms[1])
        job = self._queue(studio.OPENPI)

        sdk = _FakeSDK(self.clock, self.app.live)
        self._run(job, sdk)

        self.assertEqual(len(sdk.moves), 1)
        self.assertEqual(sdk.moves[0][2], path.durations[-1])
        np.testing.assert_allclose(sdk.moves[0][1], path.arms[-1])

    def test_prepare_and_park_are_no_ops_when_already_at_endpoint(self):
        for name in (studio.OPENPI, studio.PARK):
            with self.subTest(preset=name):
                self.app.live = _pose(studio.PREPARE_PATHS[name].arms[-1])
                self._confirm(name)
                self.assertFalse(self.app.moving)
                self.assertTrue(self.app.jobs.empty())

    def test_arbitrary_bent_pose_above_threshold_moves_directly_to_openpi(self):
        self.app.moving = False
        self.app.live = _pose(_BENT)
        job = self._queue(studio.OPENPI)
        sdk = _FakeSDK(self.clock, self.app.live, tcp_z=(-0.57, -0.6))
        self._run(job, sdk)
        self.assertEqual(len(sdk.moves), 1)
        np.testing.assert_allclose(sdk.moves[0][1], studio.PREPARE_PATHS[studio.OPENPI].arms[-1])

    def test_arbitrary_pose_uses_side_waypoint_for_both_oem_low_arm_conditions(self):
        side = studio.PREPARE_PATHS[studio.OPENPI].arms[1]
        cases = (
            ("near hanging by joints", _HANGING, (-0.4, -0.4)),
            ("right TCP below threshold", _BENT, (-0.4, -0.62)),
            ("left TCP below threshold", _BENT, (-0.62, -0.4)),
        )
        for description, q14, tcp_z in cases:
            with self.subTest(case=description):
                self.app.moving = False
                self.app.live = _pose(q14)
                job = self._queue(studio.OPENPI)
                sdk = _FakeSDK(self.clock, self.app.live, tcp_z=tcp_z)
                self._run(job, sdk)
                goal = studio.PREPARE_PATHS[studio.OPENPI].arms[-1]
                np.testing.assert_allclose([q for _, q, _ in sdk.moves], [side, goal])

    def test_confirmation_park_from_arbitrary_pose_routes_through_side_waypoint(self):
        side = studio.PREPARE_PATHS[studio.OPENPI].arms[1]
        self.app.live = _pose(_BENT)
        job = self._queue(studio.PARK)

        self.assertIs(job.prepare, studio.PREPARE_PATHS[studio.PARK])
        sdk = _FakeSDK(self.clock, self.app.live)
        self._run(job, sdk)
        self.assertEqual([duration for _, _, duration in sdk.moves], [4.0, 4.0])
        np.testing.assert_allclose([q for _, q, _ in sdk.moves], [side, studio.PARK_RAD])
        self.assertEqual(sdk.actual.q[14:], self.app.live.q[14:])
        self.assertEqual(sdk.actual.claws, self.app.live.claws)

    def test_park_lifts_and_tucks_only_forward_extended_arm_before_side_waypoint(self):
        side = studio.PREPARE_PATHS[studio.OPENPI].arms[1]
        q14 = _BENT.copy()
        q14[10] = -1.2  # The right arm is forward but its elbow is already folded.
        self.app.live = _pose(q14)
        job = self._queue(studio.PARK)

        sdk = _FakeSDK(self.clock, self.app.live, tcp_x=(0.45, 0.45))
        self._run(job, sdk)
        lifted = q14.copy()
        lifted[0] -= 0.30
        lifted[3] = -0.8
        self.assertEqual([duration for _, _, duration in sdk.moves], [3.0, 4.0, 4.0])
        np.testing.assert_allclose([q for _, q, _ in sdk.moves], [lifted, side, studio.PARK_RAD])

    def test_park_from_the_side_waypoint_sends_only_the_final_move(self):
        side = studio.PREPARE_PATHS[studio.OPENPI].arms[1]
        self.app.live = _pose(side)
        job = self._queue(studio.PARK)

        sdk = _FakeSDK(self.clock, self.app.live)
        self._run(job, sdk)
        self.assertEqual(len(sdk.moves), 1)
        self.assertEqual(sdk.moves[0][2], 4.0)
        np.testing.assert_allclose(sdk.moves[0][1], studio.PARK_RAD)

    def test_no_job_is_queued_offline_read_only_or_disconnected(self):
        for flag in ("offline", "read_only"):
            with self.subTest(flag=flag), patch.object(self.app.args, flag, True):
                self._confirm(studio.OPENPI)
                self.assertFalse(self.app.moving)
                self.assertTrue(self.app.jobs.empty())
        self.app.want_connection = False
        self._confirm(studio.OPENPI)
        self.assertTrue(self.app.jobs.empty())

    def test_worker_selects_prepare_route_from_fresh_pose_not_queue_pose(self):
        job = self._queue(studio.OPENPI)  # UI last saw the parking pose.
        sdk = _FakeSDK(self.clock, _pose(_BENT))
        self._run(job, sdk)
        self.assertEqual(len(sdk.moves), 1)
        np.testing.assert_allclose(sdk.moves[0][1], studio.PREPARE_PATHS[studio.OPENPI].arms[-1])

    def test_worker_stops_if_agreed_move_has_no_arrival_feedback(self):
        job = self._queue(studio.OPENPI)
        sdk = _FakeSDK(self.clock, self.app.live, stuck=True)
        with self.assertRaises(studio.JobStopped):
            self._run(job, sdk)
        self.assertEqual(len(sdk.moves), 1)

    def test_preflight_failure_prevents_confirmation(self):
        self.app.ik.check_move_j.side_effect = RuntimeError("self-collision")
        self._confirm(studio.OPENPI)
        self.event.client.gui.add_modal.assert_not_called()
        self.assertIn("self-collision", self.app.action_status.content)
        self.assertTrue(self.app.jobs.empty())

    def test_expired_modal_or_drift_does_not_queue(self):
        for drift in (False, True):
            self.app.confirm(self.event, "path", prepare_name=studio.OPENPI)
            submit = self.event.client.gui.add_button.return_value.on_click.call_args.args[0]
            if drift:
                self.app.live = _pose(_BENT)
            else:
                self.clock.now += 46.0
            submit(None)
            self.assertTrue(self.app.jobs.empty())

    def test_cancel_during_blocked_move_stops_second_stage_without_holding_gui_lock(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event, Thread

        sdk = _FakeSDK(self.clock, self.app.live)
        job = self._queue(studio.OPENPI)
        entered, release = Event(), Event()
        original = sdk.move_j

        def blocked(*args, **kwargs):
            original(*args, **kwargs)
            entered.set()
            if not release.wait(3):
                raise TimeoutError()

        sdk.move_j = blocked
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(self._run, job, sdk)
            try:
                self.assertTrue(entered.wait(1))
                cancel = Thread(target=self.app.cancel_remaining, args=(None,))
                cancel.start()
                self.assertTrue(job.cancelled.wait(1))
                cancel.join(1)
            finally:
                release.set()
            with self.assertRaises(studio.JobStopped):
                running.result(timeout=2)
        self.assertEqual(len(sdk.moves), 1)
        self.assertIsNone(sdk.pending)
