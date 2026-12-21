"""Offline regression tests for time scaling, review and simulation boundaries."""

import json
from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio import cli
from tron2_pose_studio.reach.world import Scene
from tron2_pose_studio.station.timing import SIM_CAPS, parameterize

TIMING = find_spec("ruckig") and find_spec("ompl")


class StudioModes(TestCase):
    def test_studio_accepts_explicit_motion(self):
        args = SimpleNamespace(studio=True, enable_motion=True, fetch_model=False)
        with patch.object(cli, "parse_options", return_value=args), patch.object(cli, "models") as models:
            models.side_effect = ValueError("model sentinel")
            with self.assertRaisesRegex(SystemExit, "model sentinel"):
                cli.main()
            models.assert_called_once_with(args)


@skipUnless(TIMING, "Needs reach extra")
class TimingTests(TestCase):
    def setUp(self):
        u = np.linspace(0, 1, 17)
        self.q = np.column_stack([u, u**2, np.sin(2 * u), np.zeros((len(u), 4))])
        self.route, self.trace = parameterize(self.q, lambda path, step: True)

    def test_continuous_detour(self):
        r = self.route
        self.assertEqual(r.mode, "spline")
        self.assertLessEqual(np.max(abs(np.diff(self.trace, axis=0))), 0.0050001)
        np.testing.assert_allclose(r.sample(r.times)[0], self.q, atol=1e-10)
        for x in r.sample([0, r.duration])[1:3]:
            np.testing.assert_allclose(x, 0, atol=1e-10)
        self.assertGreater(np.min(r.sample(r.times[1:-1])[1][:, 0]), 0)
        for x, cap in zip(r.sample(np.linspace(0, r.duration, 10001))[1:], SIM_CAPS):
            self.assertLessEqual(np.max(abs(x)), np.deg2rad(cap) + 1e-9)
        t = r.duration * 0.43
        h = 1e-6
        for before, after, derivative in zip(r.sample(t - h), r.sample(t + h), r.sample(t)[1:]):
            np.testing.assert_allclose((after - before) / (2 * h), derivative, atol=1e-6)

    def test_blocked_smoothing_preserves_original(self):
        r, trace = parameterize(self.q, lambda path, step: False)
        self.assertEqual(r.mode, "stops")
        np.testing.assert_equal(trace, self.q)
        q, v, a, _ = r.sample(r.times)
        np.testing.assert_allclose(q, self.q, atol=1e-10)
        np.testing.assert_allclose(v, 0, atol=1e-10)
        np.testing.assert_allclose(a, 0, atol=1e-10)
        self.assertLess(self.route.duration, r.duration)

    def test_speed_scaling_is_not_playback(self):
        for path in (self.q, self.q[[0, -1]], np.tile(self.q, (1, 2))):
            r, _ = parameterize(path, lambda path, step: True)
            t = np.linspace(0, r.duration, 1001)
            slow = r.scaled(25)
            self.assertEqual(slow.duration, r.duration * 4)
            for order, (a, b) in enumerate(zip(r.sample(t), slow.sample(4 * t))):
                np.testing.assert_allclose(a / 4**order, b, atol=1e-10)
        for x in (0, 9, 101, True, 10.5):
            with self.assertRaises(ValueError):
                self.route.scaled(x)

    def test_export_fixed_arm_head_and_grippers(self):
        scene = Scene("", "", ())
        r = self.route.scaled(50)
        data = json.loads(r.export(scene, "right", "C2"))
        self.assertTrue(data["simulation_only"])
        self.assertEqual(data["gripper_opening_percent"], list(scene.openings))
        t = np.array(data["time_s"])
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertLessEqual(np.diff(t).max(), 0.01000001)
        self.assertEqual(t[-1], r.duration)
        self.assertTrue(np.isin(r.times, t).all())
        for key, expected in zip(["q_rad", "dq_rad_s", "ddq_rad_s2", "jerk_rad_s3"], r.sample(t)):
            q = np.array(data[key])
            self.assertEqual(q.shape, (len(t), 16))
            np.testing.assert_equal(q[:, 7:14], expected)
            still = np.r_[0:7, 14:16]
            fixed = np.asarray(scene.start)[still] if key == "q_rad" else 0
            np.testing.assert_allclose(q[:, still] - fixed, 0)

    def test_stationary_and_invalid(self):
        r, _ = parameterize(np.ones((3, 7)))
        self.assertGreater(r.duration, 0)
        np.testing.assert_equal(r.sample(r.duration)[0], np.ones(7))
        for path in ([], [[1], [2]], np.ones((1, 7)), np.full((2, 7), np.nan)):
            with self.assertRaises(ValueError):
                parameterize(path)

    def test_review_rejects_stale_and_colliding_candidates(self):
        from tron2_pose_studio.station.app import reviewed

        t = Mock()
        t.start = self.q[0]
        w = Mock(task=t)
        w.check.side_effect = [False, True]
        paths = [{"path": self.q[i].tolist()} for i in [[1, -1], [0, 2, -1], [0, -1]]]
        result = {"paths": paths, "free": [self.q[1].tolist(), self.q[-1].tolist()], "scores": [[1], [2]]}
        with patch("tron2_pose_studio.station.app.World", return_value=w):
            out = reviewed([(t, [])], Event(), lambda: result)
            self.assertEqual(w.check.call_count, 2)
            self.assertEqual(out["scores"], [[2], [1]])
            self.assertEqual(out["paths"], [paths[-1]])
            w.check.side_effect = None
            w.check.return_value = False
            out = reviewed([(t, [])], Event(), lambda: result)
            self.assertEqual(out["status"], "review_failed")
            self.assertFalse(out["paths"])

    def test_ui_cannot_submit_commands_or_reuse_old_revision(self):
        from tron2_pose_studio.station.app import Station

        app = Station.__new__(Station)
        app.route = self.route
        app.revision = 3
        app.percent = 100
        app.program = SimpleNamespace(preview=False)
        app.editors = set()
        app.index = app.derivative = 0
        app.page = "workspace"
        app.t = self.route.duration * 0.3
        app.speed = 4
        app.trajectory_action("a", [3, 100, "scale", 50])
        self.assertEqual(app.speed, 4)
        self.assertAlmostEqual(app.t, app.route.duration * 0.3)
        for invalid in ([3, 100, "preview", None], [2, 50, "preview", None], [3, 50, "execute", None]):
            with self.assertRaises(ValueError):
                app.trajectory_action("a", invalid)
        app.trajectory_action("a", [3, 50, "preview", None])
        self.assertTrue(app.playing)
        self.assertEqual((app.t, app.speed, app.loop), (0, 1, False))
        app.dual = False
        app.vision = SimpleNamespace(inspect=False)
        app.link = Mock(busy=False, owner="a")
        app.peers = app.access = {"a": True}
        for command in ("control", "hold", "commit"):
            with self.assertRaises(ValueError):
                app.apply("link", [command, 3], "a")
        app.link.confirm.assert_not_called()
