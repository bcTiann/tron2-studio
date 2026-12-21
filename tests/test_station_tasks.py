"""Phase three. No sockets, firmware, external processes or machine-specific recordings."""

from contextlib import redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from threading import Event
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT, LEGACY
from tron2_pose_studio.reach.world import READY, Scene, Task, World
from tron2_pose_studio.station.link import Direct, Link, Monitor, Rehearsal, frame

HAS_REACH = find_spec("ompl") is not None
if HAS_REACH:
    from tron2_pose_studio.station.sequence import (
        Program,
        Step,
        build,
        demo,
        exact,
        with_pose,
    )


class FeedbackTests(TestCase):
    def setUp(self):
        self.pose = Pose(READY, (50.0, 50.0))
        self.client = Rehearsal(self.pose)
        self.link = Link(parse_options(["--offline", "--studio"]), Mock(), lambda uid: True)

    def test_modes(self):
        device = ["--robot-host", "controller.invalid", "--robot-id", "DACH_TRON2A_TEST"]
        args = parse_options(["--studio", "--read-only", *device])
        self.assertFalse(args.connect or args.enable_motion or args.offline)
        with redirect_stderr(StringIO()):
            for extra in [
                [],
                ["--enable-motion"],
                ["--read-only", "--reach-snapshot", "bad"],
                ["--read-only", "--camera-host", "cam"],
                ["--offline"],
            ]:
                with self.assertRaises(SystemExit):
                    parse_options(["--studio", *device, *extra])
        arm = parse_options(
            ["--studio", *device, "--enable-motion", "--bundle", "bundle", "--calibration-root", "."]
        )
        self.assertFalse(arm.connect or arm.read_only)

    def test_read_only_transport(self):
        client = Monitor("controller.invalid", 5000, "DACH_TRON2A_TEST")
        client._ws = Mock()
        for key in ("request_movej", "request_set_limx_2fclaw_cmd", "request_moveh", "request_servoj"):
            with self.assertRaises(RuntimeError):
                client._send_request(key, {}, "test")
        client._ws.send.assert_not_called()

    def test_read_only_287_feedback_clock(self):
        monitor = Monitor("controller.invalid", 5000, "demo")
        monitor.controller_version = (2, 8, 7)

        def read(client, joint, claw):
            def reply(key, body):
                result = self.client.request(key, body)
                result["data"]["timestamp"] = joint if "joint" in key else claw
                return result

            with patch.object(client, "request", side_effect=reply):
                return frame(client)

        first = read(monitor, 1000, 1005)
        second = read(monitor, 1150, 1154)
        self.assertEqual(first.stamps, (1.0, 1.005))
        self.assertTrue(second.still(first))
        self.assertFalse(read(monitor, 2000, 1400).fresh())
        self.assertFalse(read(monitor, 1150, 1154).still(second))
        monitor.controller_version = (2, 7, 3)
        self.assertFalse(read(monitor, 1000, 1005).fresh())

    def test_fresh_pairs(self):
        a = frame(self.client)
        b = frame(self.client)
        self.assertTrue(b.still(a))
        self.assertFalse(a.still(a))
        self.assertFalse(b.still(replace(a, when=a.when - 10)))
        self.assertFalse(replace(b, stamps=(10.0, 5.0)).fresh())
        self.assertFalse(replace(b, slow=False).still(a))
        self.assertFalse(replace(b, pose=replace(b.pose, claws=(49.0, 50.0))).still(a))
        self.assertFalse(replace(b, version=(2, 7, 3)).still(a))

    def test_confirmation_bound_to_owner_plan_and_epoch(self):
        l = self.link
        l.owner = "peer"
        f = frame(self.client)
        l.accept(0, f, True)
        direct = Direct(Task(Scene("", "", ()), limits=CURRENT), READY[:7], (1, 2, 3), 3)
        self.assertEqual(l.gate(None), "direct")
        self.assertEqual(l.gate(direct), "ready")
        with self.assertRaises(ValueError):
            l.confirm("other", "control", 1, direct)
        l.confirm("peer", "control", 1, direct)
        l.confirm("peer", "hold", 1, direct)
        with self.assertRaises(ValueError):
            l.confirm("peer", "commit", 1, direct)
        self.assertIsNone(l.command)
        l.confirm("peer", "hold", 1, direct)
        l.hold = (monotonic() - 1.65, 1, direct)
        with self.assertRaises(ValueError):
            l.confirm("peer", "commit", 2, direct)
        self.assertIsNone(l.command)
        l.confirm("peer", "hold", 2, direct)
        l.hold = (monotonic() - 1.65, 2, direct)
        l.confirm("peer", "commit", 2, direct)
        self.assertIs(l.command, direct)
        with self.assertRaises(ValueError):
            l.confirm("peer", "commit", 2, direct)
        l.close()
        self.assertFalse(l.accept(0, f, True))
        self.assertIsNone(l.command)

    def test_fail_closed(self):
        l = self.link
        l.owner = "peer"
        f = frame(self.client)
        for change in [{"identified": False}, {"version": (2, 7, 3)}, {"when": f.when - 2}]:
            l.accept(0, replace(f, **change), True)
            with self.assertRaises(ValueError):
                l.confirm("peer", "control", 1, None)
        l.capable = False
        l.accept(0, f, True)
        self.assertEqual(l.gate(None), "readonly")

    @patch("tron2_pose_studio.station.link.Tron2OfficialClient.connect", side_effect=AssertionError)
    def test_offline_is_in_memory(self, connect):
        seen = Event()
        self.link.post = lambda k, v: seen.set() if k == "feedback" and v[-1] else None
        self.link.connect("peer", Scene("", "", ()))
        try:
            self.assertTrue(seen.wait(2))
        finally:
            self.link.close()
            self.link.thread.join(1)
        connect.assert_not_called()


@skipUnless(HAS_REACH and assets.CACHE.is_dir(), "Requires reach and local verified model")
class SequenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--studio", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal), limits=CURRENT)
        cls.steps = demo()
        cls.clips, cls.error = build(cls.task, cls.steps, [], Event())

    def test_recheck_all_frames_and_finger_sweep(self):
        self.assertFalse(self.error)
        self.assertEqual(len(self.clips), 7)
        pose = np.array([*READY, 50.0, 50.0])
        for step, c in zip(self.steps, self.clips, strict=True):
            np.testing.assert_allclose(c.coords[0], pose)
            for t in np.linspace(0, c.length, 21):
                mid = c.sample(t)
                task = replace(self.task, scene=with_pose(self.task.scene, mid))
                w = World(task)
                self.assertTrue(w.valid(task.start))
                if step.kind == "linear":
                    point = w.fk(task.start)[0]
                    np.testing.assert_allclose(point[:2], [0.40, 0.10], atol=0.0002)
            pose = c.coords[-1]
        np.testing.assert_allclose(pose, [*READY, 50.0, 50.0])

    def test_edit_reuses_only_valid_prefix(self):
        p = Program()
        p.reset(self.task)
        p.steps = list(self.steps)
        p.clips = list(self.clips)
        rev = p.revision
        p.edit("copy", 2)
        self.assertEqual(p.clips, self.clips[:3])
        p.finish(rev, Mock())
        self.assertEqual(len(p.clips), 3)
        p.edit("delete", 3)
        p.edit("move", 3, 1)
        self.assertEqual(len(p.clips), 1)
        p.edit("replace", 0, Step("wait", "left", (1,)))
        self.assertFalse(p.clips)
        p.edit("insert", 0, self.steps[0])
        p.clips = list(self.clips[:1])
        p.reset(replace(self.task, limits=LEGACY))
        self.assertFalse(p.clips)

    def test_halt_on_bad_transition(self):
        clips, reason = build(
            self.task,
            [Step("head", "right", (0.03, 0.05)), Step("joint", "left", (9,) * 7), *demo()],
            [],
            Event(),
        )
        self.assertEqual(reason, "limits")
        self.assertEqual(len(clips), 1)
        np.testing.assert_allclose(clips[0].coords[-1, 14:16], [0.03, 0.05])
        for kind, v in (("gripper", -1), ("wait", float("nan")), ("wait", 0), ("unknown", 2)):
            with self.assertRaises(ValueError):
                Step(kind, "left", (v,))

    def test_exact_and_preflight(self):
        q = tuple(self.clips[0].coords[-1, :7])
        cm = self.steps[0].values[:3]
        r = exact(self.task, cm, q, True, Event())
        self.assertTrue(r["C"])
        self.assertEqual([list(q)], r["free"])
        direct = Direct(self.task, q, cm, 4)
        fake = Rehearsal(Pose(READY, (50.0, 50.0)))
        a, b = frame(fake), frame(fake)
        self.assertEqual(direct.prepare(a, b).q[:7], q)
        changed = replace(b, pose=replace(b.pose, q=(*READY[:15], 0.2)))
        for first, last in [
            (a, a),
            (a, replace(b, identified=False)),
            (replace(a, pose=changed.pose), changed),
        ]:
            with self.assertRaises(ValueError):
                direct.prepare(first, last)
        for invalid in [
            replace(direct, task=replace(self.task, limits=LEGACY)),
            replace(direct, cm=(10, 20, 30)),
        ]:
            with self.assertRaises(ValueError):
                invalid.prepare(a, b)
