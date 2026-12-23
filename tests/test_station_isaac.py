"""Exercise the simulation bridge without SSH, physical hardware or Isaac Lab."""

import json
import shlex
import struct
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import BytesIO, StringIO
from queue import Queue
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np

from tron2_pose_studio.cli import parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.station import ISAAC_TASKS
from tron2_pose_studio.station.isaac import CameraView, Isaac, Lens, launch, receive, route_rows

ARGS = [
    "--studio",
    "--offline",
    "--robot-id",
    "DACH_TRON2A_EXAMPLE",
    "--bundle",
    "bundle",
    "--calibration-root",
    ".",
    "--isaac-host",
    "sim",
    "--isaac-root",
    "/lab",
]
POSE = Pose.read([0] * 16, [50, 90])
CV = find_spec("cv2") is not None


class BridgeTests(TestCase):
    def test_isolation(self):
        for extra in (
            ["--enable-motion"],
            ["--read-only"],
            ["--robot-host", "real"],
            ["--isaac-host", "-option"],
            ["--isaac-root", "relative"],
            ["--rgbd-snapshot", "."],
        ):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_options(ARGS + extra)
        if CV:
            self.assertTrue(parse_options(ARGS).offline)

    def test_task_needs_simulation_and_known_layout(self):
        for args in (
            ["--studio", "--offline", "--isaac-task", "stack_bowls"],
            ARGS + ["--isaac-task", "unknown_scene"],
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_options(args)
        with self.assertRaises(ValueError):
            launch("sim", "/lab", "stack_blocks; exit")

    @skipUnless(CV, "requires camera")
    def test_task_reaches_both_remote_processes(self):
        self.assertEqual(parse_options(ARGS).isaac_task, "stack_blocks")
        for task in ISAAC_TASKS:
            with self.subTest(task=task):
                sim = Isaac(parse_options(ARGS + ["--isaac-task", task]), None, Mock())
                self.addCleanup(sim.close)
                script = shlex.split(sim.command[-1])[2]
                self.assertIn(f"task={task}\n", script)
                self.assertIn("task_name: $task/", script)
                self.assertIn('--task_name "$task"', script)

    def test_busy_gpu_exits_after_one_check(self):
        import subprocess
        from unittest.mock import patch

        events = Queue()
        sim = Isaac(Obj(isaac_host="sim", isaac_root="/lab"), None, lambda *args: events.put(args))
        self.addCleanup(sim.close)
        script = shlex.split(sim.command[-1])[2]
        selection = script[script.index("candidates() {"):script.index("export CUDA_VISIBLE_DEVICES=")]
        result = subprocess.run(
            ["bash", "-c", """
set -eo pipefail
task=mock
root=/unused
size=1
nvidia-smi() {
  echo checked >&2
  echo '0, 22000, 80, 2000'
}
""" + selection],
            input=b"x", capture_output=True, timeout=3,
        )
        self.assertEqual(result.returncode, 75)
        self.assertEqual(result.stderr.count(b"checked"), 1)
        self.assertEqual(result.stdout, b"")
        proc = Mock(stdout=BytesIO(), stdin=BytesIO(), returncode=result.returncode)
        with patch("subprocess.Popen", return_value=proc) as launch_mock:
            sim.worker.start()
            self.assertEqual(events.get(timeout=3), ("_lost", 0))
            launch_mock.assert_called_once()
            self.assertTrue(sim.gpu_unavailable)
            self.assertFalse(sim.request.is_set())

    def test_bad_frames(self):
        for sizes in ([1], [1] * 6, [-1] * 6, [2000001] * 6):
            header = json.dumps({"q": [0] * 16, "claws": [0, 0], "sizes": sizes}).encode()
            with self.assertRaises((EOFError, ValueError)):
                receive(BytesIO(struct.pack("!I", len(header)) + header))

    def test_resample_preserves_detour_and_inactive_joints(self):
        route = Obj(duration=0.009, sample=lambda t: (np.tile([[1], [3], [2]], (1, 7)),))
        st = Obj(route=route, index=0, teach=False, dual=False, side="right")
        rows = route_rows(st, POSE)
        np.testing.assert_equal(rows[:, 7], [1, 3, 2])
        np.testing.assert_equal(rows[:, :7], 0)
        np.testing.assert_equal(rows[:, 14:], [[0, 0, 50, 90]] * 3)
        st.dual = True
        route.sample = lambda t: (np.tile(t[:, None], (1, 14)),)
        np.testing.assert_allclose(route_rows(st, POSE)[:, -5], [1/300, 2/300, 0.009])
        st.index = 1
        with self.assertRaises(ValueError):
            route_rows(st, POSE)

    def test_teach_feedback_replaces_previous_plan_start(self):
        sim = Isaac(Obj(isaac_host="sim", isaac_root="/lab"), None, Mock())
        self.addCleanup(sim.close)
        sim.pose = POSE
        old = (object(), "edited", "left", object(), object(), 3, object())
        station = Mock(teach=True, before=old)
        station.limits.accepts.return_value = True
        self.assertTrue(sim.sync(station))
        self.assertEqual(station.before, (station.scene, "isaac", "left", old[3], None, 0, None))

    def test_state_and_camera_coalesce_independently(self):
        events = []
        sim = Isaac(Obj(isaac_host="sim", isaac_root="/lab"), None, events.append)
        self.addCleanup(sim.close)
        for i in range(10):
            sim.notify("_joints", i)
            sim.notify("_camera", 10 + i)
        self.assertEqual(events, ["_joints", "_camera"])
        self.assertEqual((sim.pop("_joints"), sim.pop("_camera")), (9, 19))

    @skipUnless(find_spec("ompl"), "requires reach")
    def test_sync_stale_recovery_and_disconnect(self):
        events = []
        sim = Isaac(Obj(isaac_host="sim", isaac_root="/lab"), None, events.append)
        self.addCleanup(sim.close)
        station = Mock(peers={}, teach=False, scene=Obj(start=[0.1] * 16, openings=[50, 90]))
        station.limits.accepts.return_value = True
        for now in (1, 6):
            sim.notify("_joints", {"pose": POSE, "command": 0, "moving": False})
            self.assertTrue(sim.consume(station, [("_joints", None, None)], now)[1])
            self.assertEqual(sim.status, "live")
            self.assertIs(sim.aligned(station), False)
            sim.consume(station, [], now + 4)
            self.assertEqual(sim.status, "stale")
        station.load.assert_called_once_with(POSE.q, POSE.claws, "isaac")
        sim.consume(station, [("_lost", None, None)], 11)
        self.assertEqual(sim.status, "lost")
        station.vision.close.assert_called_once()

    @skipUnless(CV, "requires camera")
    def test_studio_filters_only_stand_during_replay(self):
        from tron2_pose_studio.station.isaac_worker import reset_studio_scene

        saved = {
            "Geometry": {"camera_stand": [{}], "cup_holder": [{}], "test_tube_slot": [{}]},
            "Table": {"material": "wood"},
            "Rigid": {"blocks": [{}]},
        }
        load = Mock(return_value=saved)
        seeds = Obj(seed_list=[0], get_seeds=Mock(return_value=[0]), get_seed_scene_info=load)
        seen = []
        env = Obj(seed_manager=seeds, reset=lambda seed: seen.append(seeds.get_seed_scene_info(seed[0])))
        reset_studio_scene(env)
        self.assertEqual(seen, [{**saved, "Geometry": {"cup_holder": [{}], "test_tube_slot": [{}]}}])
        self.assertIn("camera_stand", saved["Geometry"])
        self.assertIs(seeds.get_seed_scene_info, load)
        self.assertEqual(env.env_seeds, [0])
        load.return_value = {"Table": {}}
        reset_studio_scene(env)
        self.assertEqual(seen[-1], {"Table": {}})

    @skipUnless(CV, "requires camera")
    def test_worker_selects_filtered_layout_and_restores_loader_on_failure(self):
        from tron2_pose_studio.station.isaac_worker import reset_studio_scene

        loader = Mock()
        seeds = Obj(seed_list=[2, 7, 11], idx=0, get_seed_scene_info=loader)
        seeds.get_seeds = lambda max_count: seeds.seed_list[seeds.idx : seeds.idx + max_count]
        env = Obj(seed_manager=seeds, reset=Mock(side_effect=RuntimeError("reload failed")))
        with self.assertRaises(RuntimeError):
            reset_studio_scene(env, 1)
        env.reset.assert_called_once_with(seed=[7])
        self.assertIs(seeds.get_seed_scene_info, loader)
        for invalid in (-1, True, 3):
            with self.assertRaises(ValueError):
                reset_studio_scene(env, invalid)

    @skipUnless(CV, "requires camera")
    def test_transport_and_backpressure(self):
        from tron2_pose_studio.station.isaac_worker import latest, send

        pipe = BytesIO()
        send(pipe, {"q": [0] * 16, "claws": [50, 90]}, [b"test"] * 6)
        pipe.seek(0)
        header, data = receive(pipe)
        self.assertEqual(header["pose"], POSE)
        self.assertEqual(data, [b"test"] * 6)
        mailbox = Queue(1)
        latest(mailbox, 1)
        latest(mailbox, 2)
        self.assertEqual(mailbox.get_nowait(), 2)

    @skipUnless(CV, "requires camera")
    def test_click_matches_cloud_and_invalid_depth_is_ignored(self):
        matrix = np.array([[500.0, 0, 320.5], [0, 500, 240.5], [0, 0, 1]])
        lens = Lens(Obj(matrix=matrix, distortion=np.zeros(5)))
        depth = np.zeros((480, 640), np.uint16)
        depth[240, 320] = 500
        transform = np.eye(4)
        transform[0, 3] = 0.25
        view = CameraView(Obj(depth=depth, rays=lens.rays, rgb=np.zeros((480, 640, 3))), transform)
        np.testing.assert_allclose(view.pick(0.5, 0.5), [0.25, 0, 0.5])
        np.testing.assert_allclose(view.points(5)[0], [view.pick(0.5, 0.5)])
        with self.assertRaises(ValueError):
            view.pick(0, 0)


class TableTests(TestCase):
    def test_fixture_in_robot_coordinates(self):
        from tron2_pose_studio.reach.world import Scene
        from tron2_pose_studio.station.isaac import stack_blocks_scene

        original = Scene("", "", ())
        sim = stack_blocks_scene(original)
        self.assertEqual(original.table_bounds_cm, (24.6, 224.6, -200.0, 200.0))
        self.assertEqual(sim.table_bounds_cm, (9, 119, -63, 77))
        np.testing.assert_allclose(sim.table_center, [0.64, 0.07, -0.505])
        x, y, z = sim.above_table(np.array([8, 9, 119, 120]), np.array([-64, -63, 77, 78]), np.array([-1, 0]))
        np.testing.assert_array_equal(x, [False, True, True, False])
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(z, [False, True])

    @skipUnless(find_spec("ompl"), "requires reach")
    def test_visual_edge_uses_box_local_coordinates(self):
        from unittest.mock import patch

        from tron2_pose_studio.reach.view import View
        from tron2_pose_studio.reach.world import Scene
        from tron2_pose_studio.station.isaac import stack_blocks_scene

        sim = stack_blocks_scene(Scene("", "", ()))
        server = Mock()
        with patch("tron2_pose_studio.reach.view.attachments", return_value=[]):
            View(server, sim, None, False)
        box = server.scene.add_box.call_args.kwargs
        self.assertEqual(box["dimensions"], sim.table_size)
        local = server.scene.add_line_segments.call_args.args[1]
        np.testing.assert_allclose(local + box["position"], [[[0.09, -0.63, -0.48], [0.09, 0.77, -0.48]]])

    @skipUnless(find_spec("ompl"), "requires reach")
    def test_collision_box_and_cache(self):
        from dataclasses import replace

        from tron2_pose_studio import assets
        from tron2_pose_studio.cli import models
        from tron2_pose_studio.reach.batch import key
        from tron2_pose_studio.reach.world import Scene, Task, World
        from tron2_pose_studio.station.isaac import stack_blocks_scene

        if not assets.CACHE.is_dir():
            self.skipTest("needs verified local TRON2 model")
        args = parse_options(["--reach", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        original = Scene.load(args.collision_xml, cal)
        sim = stack_blocks_scene(original)
        for scene in (original, sim):
            m = World(Task(scene)).m
            desk = m.geom("desk")
            np.testing.assert_allclose(desk.pos - m.body("base_Link").pos, scene.table_center)
            np.testing.assert_allclose(desk.size * 2, scene.table_size)
        keys = {
            key(Task(s))
            for s in (original, sim, replace(sim, table_y=0), replace(sim, table_size=original.table_size))
        }
        self.assertEqual(len(keys), 4)


class QuickTests(TestCase):
    def setUp(self):
        from tron2_pose_studio.reach.limits import CURRENT
        from tron2_pose_studio.reach.world import Scene

        self.sim = Isaac(Obj(isaac_host="sim", isaac_root="/lab"), None, Mock())
        self.addCleanup(self.sim.close)
        self.sim.pose = POSE
        self.sim.status = "live"
        self.sim.tx.submit = Mock()
        self.st = Mock(
            teach=False,
            peers={},
            limits=CURRENT,
            editors=set(),
            dragging=False,
            scene=Scene("", "", (), start=POSE.q, openings=POSE.claws),
        )
        self.st.vision.inspect = self.st.program.preview = False
        self.st.status = "ok"
        self.st.index = 0

    def test_idle_load_deflection_rebases_once_then_replans_manual_path(self):
        from dataclasses import replace

        self.st.source = "isaac"
        self.st.auto = False
        self.st.auto_due = None
        self.st.route = object()

        def load(q, openings, source):
            self.st.scene = replace(self.st.scene, start=q, openings=openings)
            self.st.route = None
            self.st.status = "solving"

        self.st.load.side_effect = load
        for step in range(0, 401, 4):
            q = np.zeros(16)
            q[9] = np.deg2rad(min(0.44, step * 0.004 * 0.625))
            pose = Pose.read(q, POSE.claws)
            frame = dict(pose=pose, command=0, step=step, moving=False)
            self.sim.notify("_joints", frame)
            self.sim.consume(self.st, [("_joints", None, None)], 1 + step * 0.004)
            if step == 120:
                self.st.load.assert_not_called()
                self.assertFalse(self.sim.state(self.st)["available"])
        self.st.load.assert_called_once()
        self.assertTrue(self.sim.aligned(self.st))
        self.assertIsNotNone(self.st.auto_due)
        self.assertFalse(self.st.auto)
        self.assertIsNone(self.st.route)
        self.sim.tx.submit.assert_not_called()

    def test_idle_sync_preserves_edits_and_ignores_transients(self):
        self.st.source = "isaac"
        self.st.route = None
        self.st.auto_due = None
        self.st.status = "preview"
        self.st.auto = False

        def feedback(step, shift=0.01, moving=False):
            q = np.zeros(16)
            q[9] = shift
            frame = dict(pose=Pose.read(q, POSE.claws), command=0, step=step, moving=moving)
            self.sim.notify("_joints", frame)
            self.sim.consume(self.st, [("_joints", None, None)], 1 + step * 0.004)

        feedback(0)
        feedback(20, 0)
        feedback(100, moving=True)
        for key, value in (("teach", True), ("dragging", True), ("source", "edited"), ("editors", {1})):
            prev = getattr(self.st, key)
            setattr(self.st, key, value)
            feedback(200)
            feedback(280)
            setattr(self.st, key, prev)
        feedback(300, 10)
        feedback(380, 10)
        self.st.load.assert_not_called()
        # A new task starts with command 0 even after the bridge serial advanced.
        self.sim.serial = 3
        feedback(400)
        feedback(450)
        self.st.load.assert_called_once()
        self.assertIsNone(self.st.auto_due)
        self.sim.tx.submit.assert_not_called()

    def test_run_end_at_wrist_boundary_can_plan_again(self):
        from dataclasses import replace

        # Reproduce the right wrist feedback from the 8820 stack-blocks scene.
        q = np.zeros(16)
        q[10] = np.deg2rad(-6.65011)
        q[12:14] = np.deg2rad([38.85909, 49.65376])
        pose = Pose.read(q, POSE.claws)
        self.sim.busy = True
        self.sim.notify("_joints", {"pose": pose, "command": self.sim.serial, "moving": False})
        self.sim.consume(self.st, [("_joints", None, None)], 1)
        start, openings, source = self.st.load.call_args.args
        self.assertEqual(source, "isaac")
        self.assertTrue(self.st.limits.accepts(start))
        self.assertAlmostEqual(sum(start[12:14]), self.st.limits.wrist)
        np.testing.assert_allclose(q[12:14] - start[12:14], np.deg2rad(0.11586), atol=1e-6)
        self.assertFalse(self.sim.state(self.st)["available"])  # old elbow pose
        self.st.scene = replace(self.st.scene, start=start, openings=openings)
        self.assertTrue(self.sim.state(self.st)["available"])
        self.sim.tx.submit.assert_not_called()

    def test_failed_run_sync_discards_old_route(self):
        for i, degrees in [(5, [-40, 50]), (12, [46.01, 0]), (10, [31.01])]:
            q = np.zeros(16)
            q[i : i + len(degrees)] = np.deg2rad(degrees)
            self.sim.busy = True
            self.st.status = "ok"
            frame = dict(pose=Pose.read(q, POSE.claws), command=self.sim.serial, moving=False)
            self.sim.notify("_joints", frame)
            self.sim.consume(self.st, [("_joints", None, None)], 1)
            self.st.invalidate.assert_called_once_with(defer=True)
            self.st.invalidate.reset_mock()
            self.assertEqual(self.st.status, "invalid_start")
            self.assertTrue(self.sim.state(self.st)["outsideLimits"])
            self.assertFalse(self.sim.state(self.st)["available"])
        self.st.load.assert_not_called()
        self.sim.tx.submit.assert_not_called()

    def test_wrist_projection_respects_signs_and_custom_limits(self):
        from dataclasses import replace

        from tron2_pose_studio.station.isaac import planning_start

        limits = self.st.limits
        q = np.zeros(16)
        q[5:7] = np.deg2rad([-0.02, -88.5])
        start = planning_start(q, limits)
        self.assertEqual(start[5], 0)
        self.assertAlmostEqual(start[6], -limits.wrist)
        self.assertEqual(planning_start(q, replace(limits, name="custom")), start)

    def test_layout_transition_discards_old_feedback_and_frozen_cloud(self):
        self.st.revision = 14
        self.st.vision.inspect = True
        self.sim.layout, self.sim.layouts = 2, 3
        self.sim.action(self.st, ["next", 14])
        self.st.vision.close.assert_called_once()
        self.st.invalidate.assert_called_once_with(defer=True)
        self.assertEqual(self.st.vision.status, "loading")
        self.assertEqual(self.sim.tx.submit.call_args.args[1], {"id": 1, "layout": 0})
        self.assertIsNone(self.sim.pose)
        self.sim.action(self.st, ["random", 14])
        self.sim.tx.submit.assert_called_once()
        packet = {
            "pose": POSE,
            "command": 1,
            "moving": False,
            "stream": 0,
            "episode": 0,
            "layout": 2,
            "layouts": 3,
        }
        self.sim.notify("_joints", packet)
        self.sim.notify("_camera", (packet, None, None))
        self.sim.consume(self.st, [("_joints", None, None), ("_camera", None, None)], 5)
        self.st.load.assert_not_called()
        self.st.vision.simulation_frame.assert_not_called()
        self.assertEqual(self.sim.status, "starting")
        self.sim.notify("_joints", dict(packet, layout=0, episode=1))
        self.sim.consume(self.st, [("_joints", None, None)], 6)
        self.assertEqual(self.sim.status, "live")
        self.assertEqual(self.sim.layout, 0)
        self.st.load.assert_called_once_with(POSE.q, POSE.claws, "isaac")
        self.assertFalse(self.sim.busy)

    def test_layout_navigation_wraps_and_random_is_different(self):
        self.st.revision = 42
        for action, index, count, expected in (
            ("reset", 2, 5, {2}),
            ("previous", 0, 5, {4}),
            ("next", 4, 5, {0}),
            ("random", 1, 2, {0}),
            ("random", 0, 7, set(range(1, 7))),
        ):
            with self.subTest(action=action, index=index):
                self.sim.busy = False
                self.sim.status = "live"
                self.sim.layout, self.sim.layouts = index, count
                self.sim.action(self.st, [action, 42])
                self.assertIn(self.sim.tx.submit.call_args.args[1]["layout"], expected)

    def test_task_switch_drops_previous_stream_and_allows_retry(self):
        self.st.revision = 3
        self.sim.request.clear()
        self.sim.process = Mock()
        self.sim.action(self.st, ["stack_bowls", 3])
        self.assertTrue(self.sim.request.is_set())
        self.assertIn("task=stack_bowls", self.sim.command[-1])
        self.assertEqual(self.sim.task, "stack_bowls")
        self.assertEqual(self.sim.layouts, 0)
        self.sim.notify("_joints", {"pose": POSE, "stream": 0, "episode": 0, "moving": False, "command": 0})
        self.sim.consume(self.st, [("_joints", None, None), ("_lost", 0, None)], 1)
        self.st.load.assert_not_called()
        self.assertEqual(self.sim.status, "starting")
        self.sim.process = None
        self.sim.consume(self.st, [("_lost", 1, None)], 2)
        self.assertEqual(self.sim.status, "lost")
        self.sim.action(self.st, ["retry", 3])
        self.assertEqual(self.sim.stream, 2)
        self.assertEqual(self.sim.task, "stack_bowls")
        self.assertEqual(self.sim.status, "starting")

    def test_layout_actions_require_idle_sim_and_current_revision(self):
        self.st.revision = 7
        self.sim.layouts = 1
        self.sim.action(self.st, ["random", 7])
        self.sim.action(self.st, ["stack_bowls", 6])
        self.sim.action(self.st, ["reset", 3])
        self.sim.busy = True
        self.sim.action(self.st, ["reset", 7])
        self.sim.action(self.st, ["hang_mugs", 7])
        self.st.invalidate.assert_not_called()
        self.sim.tx.submit.assert_not_called()
        self.assertEqual(self.sim.task, "stack_blocks")

    def test_preset_uses_actual_start_outside_planner_limits(self):
        q = np.array(POSE.q, dtype=float)
        q[12:14] = np.deg2rad([40,52])
        self.sim.pose = Pose.read(q, POSE.claws)
        self.st.revision = 15
        self.assertEqual(self.sim.alignment(self.st), "limits")
        self.sim.action(self.st, ["prepare", 15])
        np.testing.assert_array_equal(self.st.pool.submit.call_args.args[1].start, q)

    def test_preset_uses_feedback_and_can_stop_even_with_no_ik(self):
        from concurrent.futures import Future

        self.st.status = "no_ik"
        self.st.revision = 12
        self.st.percent = 50
        future = self.st.pool.submit.return_value = Future()
        self.st.scene = self.st.scene.__class__("", "", ())
        self.sim.action(self.st, ["park", 12])
        self.assertEqual(self.st.pool.submit.call_args.args[1].start, POSE.q)
        self.assertTrue(self.sim.busy)
        self.assertFalse(self.sim.can_adjust(self.st))
        self.sim.notify("_joints", {"pose": POSE, "command": 0, "moving": False})
        self.sim.consume(self.st, [("_joints", None, None)], 1)
        self.assertTrue(self.sim.busy)
        future.set_result(([[0.0] * 14], "MoveJ", 1.0))
        self.sim.consume(self.st, [("_preset", future, None)], 2)
        self.st.invalidate.assert_called_once_with(defer=True)
        self.assertEqual(self.sim.tx.submit.call_args.args[1]["rows"], [[0.0] * 14])
        self.sim.action(self.st, ["stop", 12])
        self.assertEqual(self.sim.tx.submit.call_args.args[1]["rows"], [])
        self.sim.notify("_joints", {"pose": POSE, "command": 2, "moving": False})
        self.sim.consume(self.st, [("_joints", None, None)], 3)
        self.st.load.assert_called_once_with(POSE.q, POSE.claws, "isaac")
        self.assertFalse(self.sim.busy)
        self.assertIsNone(self.sim.preset)

    def test_cancel_or_blocked_preset_never_submits_motion(self):
        from concurrent.futures import Future

        self.st.revision = 3
        self.sim.action(self.st, ["prepare", 2])
        self.st.pool.submit.assert_not_called()
        future = self.st.pool.submit.return_value = Future()
        self.sim.action(self.st, ["prepare", 3])
        self.sim.action(self.st, ["stop", 3])
        self.assertTrue(self.sim.plan_cancel.is_set())
        future.set_result([[0.0] * 14])
        self.sim.consume(self.st, [("_preset", future, None)], 1)
        future = self.st.pool.submit.return_value = Future()
        self.sim.action(self.st, ["park", 3])
        future.set_exception(ValueError("No clear path found"))
        self.sim.consume(self.st, [("_preset", future, None)], 2)
        self.assertEqual(self.sim.preset_issue, "blocked")
        self.assertFalse(self.sim.busy)
        self.sim.tx.submit.assert_not_called()

    def test_merging_and_clamping(self):
        self.sim.adjust(self.st, {"2": 12})
        self.sim.adjust(self.st, {"1": -120, "0": 75})
        self.sim.adjust(self.st, {"2": 66})
        self.st.invalidate.assert_called_once_with(defer=True)
        msg = self.sim.tx.submit.call_args.args[1]
        self.assertEqual(msg["id"], 3)
        self.assertEqual(set(msg["quick"]), {"0", "1", "2"})
        self.assertNotIn("rows", msg)
        np.testing.assert_allclose([msg["quick"][str(i)] for i in range(3)], [60, -np.rad2deg(1.57), 66])
        self.assertFalse(self.sim.state(self.st)["available"])

    def test_plugin_receipt_is_distinct_from_physical_completion(self):
        self.sim.submit(np.zeros((1,14)), "MoveJ", 1.)
        frame = dict(pose=POSE, command=1, moving=True, controller="LimX Arm 2.8.7",
                     armMode="MoveJ", armReceipt="moveJ accepted: 301 points, 1s")
        self.sim.notify("_joints", frame)
        self.sim.consume(self.st, [("_joints",None,None)], 1)
        state = self.sim.state(self.st)
        self.assertTrue(state["busy"])
        self.assertEqual(state["armReceipt"], frame["armReceipt"])
        self.assertEqual(state["controller"], frame["controller"])
        self.sim.notify("_joints", dict(frame, command=0, armReceipt="stale"))
        self.sim.consume(self.st, [("_joints",None,None)], 2)
        self.assertEqual(self.sim.state(self.st)["armReceipt"], frame["armReceipt"])
        self.sim.notify("_joints", dict(frame, moving=False, armMode="idle"))
        self.sim.consume(self.st, [("_joints",None,None)], 3)
        self.assertFalse(self.sim.busy)
        self.sim.submit([])
        self.assertIsNone(self.sim.state(self.st)["armReceipt"])

    def test_arm_and_auxiliary_motion_are_independent(self):
        self.sim.submit(np.zeros((15,14)), "MoveJ", 2.0)
        msg = self.sim.tx.submit.call_args.args[1]
        self.assertEqual((msg["method"], len(msg["rows"]), msg["duration"]), ("MoveJ",1,2.0))
        self.sim.adjust(self.st, {"2": 30})
        self.st.invalidate.assert_not_called()
        self.assertTrue(self.sim.state(self.st)["armRunning"])
        self.sim.action(self.st, ["stop", 0])
        self.assertEqual(self.sim.tx.submit.call_args.args[1]["rows"], [])
        self.sim.notify("_joints", dict(pose=POSE,command=3,moving=False,clawTargets=[30,90]))
        self.sim.consume(self.st, [("_joints",None,None)], 3)
        self.st.load.assert_called_once_with(POSE.q, POSE.claws, "isaac")
        self.assertEqual(self.sim.state(self.st)["clawTargets"], [30,90])
        self.assertFalse(self.sim.busy)
        self.sim.submit(np.zeros((15,14)), "ServoJ", .05)
        self.assertEqual(len(self.sim.tx.submit.call_args.args[1]["rows"]), 15)

    def test_blocked_during_transition_and_when_disconnected(self):
        for status, busy in [("starting", False), ("lost", False), ("stale", False), ("live", True)]:
            self.sim.status, self.sim.busy = status, busy
            with self.assertRaises(ValueError):
                self.sim.adjust(self.st, {"1": 10})
        self.sim.tx.submit.assert_not_called()

    def test_invalid_and_unsupported_channels(self):
        for data in (None, {}, {"0": True}, {"0": float("nan")}, {"arm": 2}, {"4": 0}, {"2": 2, "14": 3}):
            with self.assertRaises(ValueError):
                self.sim.adjust(self.st, data)
        self.st.invalidate.assert_not_called()

    @skipUnless(find_spec("ompl"), "requires reach")
    def test_only_latest_completion_loads_start(self):
        self.sim.adjust(self.st, {"2": 10})
        self.sim.adjust(self.st, {"2": 60})
        for n, moving in [(1, False), (2, True), (2, False)]:
            self.sim.notify("_joints", {"pose": Pose.read(POSE.q, [60, 90]), "command": n, "moving": moving})
            self.sim.consume(self.st, [("_joints", None, None)], 2)
            self.assertEqual(self.sim.busy, moving or n == 1)
        self.st.load.assert_called_once_with(POSE.q, (60, 90), "isaac")
        self.assertFalse(self.sim.quick)

    @skipUnless(CV, "requires camera")
    def test_worker_never_commands_unselected_joints(self):
        from tron2_pose_studio.station.isaac_worker import dispatch_axes

        target = np.arange(20, dtype=float).reshape(1, 20) * 0.01
        driver = Mock(pos=target[0])
        dispatch_axes({"2": 0, "1": 10}, driver, [14, 15], {"2": [15, 80]})
        driver.move_head.assert_called_once()
        np.testing.assert_allclose(driver.move_head.call_args.args[0], [0.14, np.deg2rad(10)])
        driver.fingers.command.assert_called_once_with(0, 0, 15, 80)

    def test_speed_force_survive_merged_packets(self):
        self.sim.adjust(self.st, {"2": dict(opening=0, speed=15, force=80)})
        self.sim.adjust(self.st, {"1": 12, "3": dict(opening=100, speed=55, force=17)})
        packet = self.sim.tx.submit.call_args.args[1]
        self.assertEqual(packet["quick"], {"2": 0, "1": 12, "3": 100})
        self.assertEqual(packet["grip"], {"2": (15, 80), "3": (55, 17)})
        for bad in (-1, 101, 3.5, None, True):
            with self.assertRaises(ValueError):
                self.sim.adjust(self.st, {"3": dict(opening=90, speed=bad, force=12)})
        self.assertEqual(self.sim.tx.submit.call_count, 2)

    def test_camera_controls_keep_unsent_teach_arm_edits(self):
        from dataclasses import replace

        self.st.teach = True
        base = self.st.scene
        draft = (0.12, *POSE.q[1:])
        self.st.before = (base, "isaac", "left", self.st.limits, object(), 1, None)
        self.st.scene = replace(base, start=draft)
        self.sim.quick = {"2": 30.0}
        self.sim.pose = Pose.read(POSE.q, [30, 90])
        self.assertTrue(self.sim.sync(self.st))
        self.assertEqual(self.st.before[0].start, POSE.q)
        self.assertEqual(self.st.before[0].openings, (30, 90))
        self.assertIsNone(self.st.before[4])
        self.st.load.assert_called_once_with(list(draft), [30, 90], "edited")

    @skipUnless(find_spec("ompl"), "requires reach")
    def test_quick_motion_cancels_path_and_scan_before_sending(self):
        from tron2_pose_studio.station.app import Station

        self.st.revision = 3
        self.st.dual = False
        self.st.task.return_value = (Mock(), (40, 10, 3.5))
        self.st.motion = None
        self.st.invalidate = lambda **kw: Station.invalidate(self.st, **kw)
        self.sim.adjust(self.st, {"1": 12})
        self.assertEqual(self.st.revision, 4)
        self.assertIsNone(self.st.route)
        self.assertIsNone(self.st.chart)
        self.assertIsNone(self.st.result)
        self.assertIsNone(self.st.auto_due)
        self.assertEqual(self.st.status, "adjusting")
        self.st.survey.sync.assert_called_once_with(*self.st.task.return_value, True, self.st.target.pyr)
        self.st.pool.submit.assert_not_called()


class IsaacPresetTests(TestCase):
    @skipUnless(find_spec("ompl"), "requires reach")
    def test_park_and_prepare_follow_clear_paths_at_isaac_table(self):
        from dataclasses import replace
        from threading import Event

        from tron2_pose_studio import assets
        from tron2_pose_studio.cli import models
        from tron2_pose_studio.reach.limits import CURRENT
        from tron2_pose_studio.reach.world import Scene, Task
        from tron2_pose_studio.station.dual import PairWorld
        from tron2_pose_studio.station.isaac import planning_start, preset_rows, stack_blocks_scene
        from tron2_pose_studio.station.quick_poses import GOALS, SPREAD

        if not assets.CACHE.is_dir():
            self.skipTest("needs verified local TRON2 model")
        args = parse_options(["--reach", "--offline", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        scene = stack_blocks_scene(Scene.load(args.collision_xml, cal))
        scene = replace(scene, start=(*GOALS["prepare"], 0.96, 0.1), openings=(100, 100))
        for name in ("park", "prepare"):
            rows, method, duration = preset_rows(scene, name, CURRENT, 50, Event())
            self.assertEqual(method, "ServoJ")
            self.assertTrue(np.any(np.all(rows == SPREAD, axis=1)))
            world = PairWorld(Task(scene, limits=CURRENT))
            self.assertEqual(rows.shape[1], 14)
            self.assertTrue(world.check([scene.start[:14], *rows], 0.005), world.failure)
            np.testing.assert_allclose(rows[-1], GOALS[name], atol=1e-8)
            q = np.r_[rows[-1], scene.start[14:]]
            if name == "park":
                q[2] += 1e-6
            scene = replace(scene, start=planning_start(q, CURRENT))
        with self.assertRaisesRegex(ValueError, "Already at pose"):
            preset_rows(scene, "prepare", CURRENT, 50, Event())
        with self.assertRaises(ValueError):
            planning_start([10.0] * 16, CURRENT)

    @skipUnless(CV, "requires camera")
    def test_worker_binds_gripper_drives_from_robot_config(self):
        from unittest.mock import patch
        from tron2_pose_studio.station.isaac_worker import AXES, robot_targets

        names = [f"{axis}_{s}_Joint" for s in "LR" for axis in AXES] + ["head_pitch_Joint", "head_yaw_Joint"]
        robot = Mock(joint_names=names)
        robot.data.joint_pos_target.clone.return_value = np.zeros((1, 16))
        env = Obj(robot_manager=Obj(robot_key=[robot]))
        config = Mock()
        with patch.dict("sys.modules", {"env.robot_manager.robot_config.tron2_gripper": config}):
            self.assertIs(robot_targets(env)[2], config.Tron2Grippers.return_value)
        config.Tron2Grippers.assert_called_once_with(names)

    @skipUnless(CV, "requires camera")
    def test_finger_input_does_not_send_moveh(self):
        from tron2_pose_studio.station.isaac_worker import dispatch_axes

        driver = Mock(pos=np.zeros(16))
        dispatch_axes({"2": 10}, driver, [14, 15])
        driver.move_head.assert_not_called()
