"""Local-only workspace analysis, synchronized planning, fixtures and camera geometry."""

import json
from base64 import b64encode
from contextlib import redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.obstacles import Obstacle
from tron2_pose_studio.reach.world import Scene, Task, World, samples
from tron2_pose_studio.station.vision import View, Vision

REACH = find_spec("ompl") is not None
if REACH:
    from tron2_pose_studio.reach.batch import key
    from tron2_pose_studio.reach.planning import evaluate, search
    from tron2_pose_studio.station import project
    from tron2_pose_studio.station.dual import PairWorld, pair_tasks, solve_pair
    from tron2_pose_studio.station.metrics import Measure, aggregate, measure
    from tron2_pose_studio.station.scan import Layout, Scan
    from tron2_pose_studio.station.scenery import Scenery, hull
    from tron2_pose_studio.station.target import Target


class RGBDTests(TestCase):
    def test_no_camera_in_offline_or_hardware_control(self):
        args = parse_options(["--offline", "--studio"])
        self.assertIsNone(args.rgbd_profile)
        cal = ["--calibration-root", ".", "--bundle", "bundle"]
        device = ["--robot-host", "controller.invalid", "--robot-id", "DACH_TRON2A_TEST"]
        with redirect_stderr(StringIO()):
            for extra in [["--offline"], ["--enable-motion", *device]]:
                with self.assertRaises(SystemExit):
                    parse_options(["--studio", *cal, *extra, "--rgbd-profile", "test"])
            with self.assertRaises(SystemExit):
                parse_options(["--studio", *cal, "--read-only", *device, "--rgbd-snapshot", "."])
        allowed = parse_options(["--studio", *cal, "--read-only", *device, "--rgbd-profile", "test"])
        self.assertFalse(allowed.connect)

    def test_projection_and_invalid_depth(self):
        frame = SimpleNamespace(
            matrix=np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1.0]]),
            depth=np.array([[0, np.nan, 3], [0.4, 0.6, 0.8], [0, 0, 0]]),
            rgb=np.zeros((3, 3, 3), np.uint8),
        )
        transform = np.eye(4)
        transform[:3, 3] = [0.1, 0.2, 0.3]
        v = View(frame, transform)
        points, colors = v.points(1)
        self.assertEqual(colors.shape, (3, 3))
        np.testing.assert_allclose(v.pick(0.9, 0.4), [0.5, 0.2, 1.1])
        np.testing.assert_allclose(points[-1], v.pick(0.9, 0.4))
        for x in [0, 0.4, 0.9, 1]:
            with self.assertRaises(ValueError):
                v.pick(x, 0.1)
        vision = Vision(parse_options(["--offline", "--studio"]), None, Mock(), Mock())
        vision.status = "live"
        with self.assertRaises(ValueError):
            vision.action("pick", [0, "head", 0.5, 0.5])
        epoch = vision.epoch
        vision.close()
        ack = Event()
        vision.accept(epoch, {"head": v}, {}, ack)
        self.assertTrue(ack.is_set())
        self.assertFalse(vision.views)


@skipUnless(REACH and assets.CACHE.is_dir(), "Requires optional reach and the local model")
class LabTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        cls.task = Task(Scene.load(args.collision_xml, cal), limits=CURRENT)
        cls.cm = (40, 10, 3.5)
        cls.result = evaluate(cls.task, cls.cm, single=True, preview=True)

    def test_saved_scene(self):
        scene = replace(self.task.scene, obstacles=(Obstacle("box", (45, 0, 5), (10, 10, 10)),))
        grid = Layout(analysis=True)
        session = SimpleNamespace(
            scene=scene,
            limits=CURRENT,
            side="left",
            target=Target(scene.height),
            partner=Target(scene.height),
            dual=True,
            program=SimpleNamespace(steps=[]),
            survey=SimpleNamespace(grid=grid, options={"layer": "D", "slices": (1,)}),
        )
        session.partner.edit([40, -15, 5, 45, 0, 0])
        camera = SimpleNamespace(position=(1.0, 2.0, 3.0), look_at=(0, 0, 0), up_direction=(0, 0, 1))
        doc = json.loads(project.save(session, SimpleNamespace(camera=camera)))
        restored, limit, targets, steps, layout, slices, view = project.load(doc, self.task.scene)
        self.assertEqual(restored, scene)
        self.assertEqual(limit, CURRENT)
        self.assertEqual((steps, layout, slices), ([], grid, (1,)))
        np.testing.assert_allclose(targets[1].goal(), session.partner.goal())
        np.testing.assert_allclose(view[0], camera.position)
        self.assertEqual(doc["schema"], "tron2-gui/1")
        legacy = dict(doc, schema="tron2-studio/1", layout=doc["layout"].copy())
        legacy["layout"].pop("yaw")
        self.assertEqual(project.load(legacy, self.task.scene)[4], grid)
        yaw_layout = dict(doc["layout"], analysis=False, yaw=True, paths=True)
        yaw_doc = dict(doc, layout=yaw_layout, layer="C")
        self.assertTrue(project.load(yaw_doc, self.task.scene)[4].yaw)
        doc["start"][0] = 20
        with self.assertRaises(ValueError):
            project.load(doc, self.task.scene)

    def test_full_analysis(self):
        rows = measure(self.task, self.result["free"], Event())
        self.assertGreater(len(rows), 1)
        vol, margin, gap, travel, count = aggregate(rows)
        self.assertEqual(count, len(self.result["free"]))
        self.assertGreater(vol, 0)
        self.assertTrue(0 <= gap <= 30)
        self.assertGreater(margin, 0)
        self.assertGreater(travel, 0)
        self.assertEqual(Measure(self.task).one(self.task.start)[3], 0.0)
        self.assertIsNone(aggregate([]))

    def test_jacobian_against_fk_difference(self):
        from scipy.spatial.transform import Rotation

        w = World(self.task)
        q = self.task.start
        cols = []
        for h in np.eye(7) * 1e-6:
            a, r = w.fk(q + h)
            b, s = w.fk(q - h)
            cols.append(np.r_[a - b, Rotation.from_matrix(r @ s.T).as_rotvec()] / 2e-6)
        j = np.array(cols).T
        self.assertAlmostEqual(Measure(self.task).one(q)[0], np.sqrt(np.linalg.det(j @ j.T)), places=7)

    def test_export_and_cache(self):
        with TemporaryDirectory() as root:
            layout = Layout(space="xy", low=(40, 10, 0), high=(41, 11, 10), height=3.5, analysis=True)
            runs = []
            for _ in range(2):
                scan = Scan(root, self.task, layout, self.cm)
                scan.run(lambda j, *args: j.update(*args))
                self.assertEqual(scan.state, "complete")
                data = json.loads(scan.export("json"))
                self.assertEqual(data["values"]["0"][4], len(self.result["free"]))
                runs.append(data["values"])
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(scan.hits, 1)

    def test_shapes_and_mesh(self):
        q = self.result["free"][0]
        self.assertTrue(World(self.task).valid(q))
        shapes = [Obstacle(k, (40, 10, 6), (16, 16, 20)) for k in ("box", "cylinder", "sphere")]
        import trimesh

        stl = trimesh.creation.box(extents=[160, 160, 200]).export(file_type="stl")
        shapes.append(replace(hull("stl", b64encode(stl), "mm"), center=(40, 10, 6)))
        for o in shapes:
            task = replace(self.task, scene=replace(self.task.scene, obstacles=(o,)))
            self.assertNotEqual(key(self.task), key(task))
            w = World(task)
            self.assertTrue(w.valid(task.start))
            self.assertFalse(w.valid(q))
            self.assertIn("fixture_1", w.failure)
        with self.assertRaises(ValueError):
            hull("obj", b64encode(b"v 0 0 0"), "cm")

    def test_drag_revision(self):
        editor = Scenery(Mock(), Mock())
        scene = editor.action(self.task, ["add", -1, "box"])
        task = replace(self.task, scene=scene)
        self.assertEqual(scene, editor.action(task, ["drop", 0, 0, [0, 0, 0]]))
        moved = editor.action(task, ["drop", 0, editor.generation, [0.4, 0.1, scene.height + 0.05]])
        self.assertEqual(moved.obstacles[0].center, (40, 10, 5))

    def test_combined_sweep_and_multiple_goals(self):
        other = Target(self.task.scene.height)
        other.tcp[1] *= -1
        pair = pair_tasks(self.task, self.cm, other)
        result = solve_pair(pair, True, Event())
        self.assertTrue(result["C"])
        w = PairWorld(self.task)
        path = result["paths"][0]["path"]
        self.assertEqual(len(path[0]), 14)
        self.assertTrue(all(w.valid(q) for q in samples(path, 0.002)))
        for i, (task, cm) in enumerate(pair):
            self.assertTrue(World(task).endpoint(path[-1][i * 7 : i * 7 + 7], task.target(cm)))
        paths, _, _, status = search(w, np.asarray(result["free"][:3]), (1.0, 3.0), cancel=Event())
        self.assertEqual(status, "ok")
        self.assertTrue(w.check(paths[0][0], 0.01))
        bad = w.task.start.copy()
        bad[12:] = [0.6, 1.0]
        self.assertFalse(w.valid(bad))

    def test_coincident_grippers_rejected(self):
        pair = pair_tasks(self.task, (40, 0, 3.5), Target(self.task.scene.height))
        right = pair[1][0]
        result = solve_pair([pair[0], (right, (40, 0, 3.5))], False, Event())
        self.assertTrue(result["A"])
        self.assertFalse(result["B"])
