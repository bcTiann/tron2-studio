"""Table contact tolerance for Studio TCP plans, without any device I/O."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio import assets
from tron2_pose_studio.cli import models, parse_options
from tron2_pose_studio.presets import Pose
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.world import JAW_SIDE, Scene, Task, World

if find_spec("ompl"):
    from tron2_pose_studio.reach.batch import key
    from tron2_pose_studio.reach.native import Kernel, library
    from tron2_pose_studio.reach.seeds import Solver
    from tron2_pose_studio.station.app import Station
    from tron2_pose_studio.station.diagnostics import review
    from tron2_pose_studio.station.dual import PairWorld
    from tron2_pose_studio.station.metrics import Measure
    from tron2_pose_studio.station.quick_poses import prepare_pair_route
    from tron2_pose_studio.station.target import Target, angles
    from tron2_pose_studio.station.timing import parameterize
    from tron2_pose_studio.station.trial_plan import prepare, proposal
    from tron2_pose_studio.station.web_motion import PathJob
    from tron2_pose_studio.tcp import SDK_FROM_TOOL
    from scipy.spatial.transform import Rotation


@skipUnless(find_spec("ompl") and assets.CACHE.is_dir(), "Requires reach and local model")
class StudioJawTests(TestCase):
    @classmethod
    def setUpClass(cls):
        args = parse_options(["--offline", "--studio", "--model-dir", str(assets.CACHE)])
        cal, _, _ = models(args)
        # Nearly vertical gripper, tilted slightly toward the left jaw.
        cls.q = np.array([-1.34169, -.08669, -3.14, -.70727, -1.22870, -.19327, .53042])
        start = (*cls.q, .025, -.254, .016, -1.557, -.252, -.018, .064, 1.038, .071)
        scene = replace(Scene.load(args.collision_xml, cal), start=start, openings=(94, 94))
        target = Target(scene.height)
        cls.task, _ = Station.task(SimpleNamespace(target=target, scene=scene, side="left", limits=CURRENT))
        w = World(cls.task)
        w.valid(cls.q)
        g = w.names.index("grasper_L_jaw_left_Link")
        i = w.m.geom_dataid[g]
        j = w.m.mesh_vertadr[i]
        verts = w.m.mesh_vert[j:j + w.m.mesh_vertnum[i]]
        cls.low = min(verts @ w.d.geom_xmat[g].reshape(3, 3)[2]) + w.d.geom_xpos[g, 2] - w.base.xpos[2]

    def test_threshold_and_native_parity(self):
        for mm in [59.99, 60, 60.01]:
            scene = replace(self.task.scene, height=self.low + mm / 1000, table_yaw=.15)
            task = replace(self.task, scene=scene)
            w = World(task)
            self.assertEqual(w.valid(self.q), mm <= 60)
            self.assertEqual(PairWorld(task).valid(scene.start[:14]), mm <= 60)
            if mm > 60:
                self.assertIn("desk_jaw_limit", w.failure)
            if library():
                solver = Solver(task)
                self.assertEqual(Kernel(solver).check(solver.world, self.q), mm <= 60)
            off = replace(task, scene=replace(scene, table_enabled=False))
            self.assertTrue(World(off).valid(self.q))

    def test_only_jaws_and_no_false_clearance(self):
        task = self.task
        strict = replace(task, jaw_overlap_m=0)
        self.assertNotEqual(key(strict), key(task))
        self.assertFalse(World(strict).valid(self.q))
        w = World(task)
        self.assertTrue(w.valid(self.q))
        self.assertEqual(w.clearance([self.q]), 0)
        self.assertEqual(Measure(task).one(self.q)[2], 0)
        m = w.m
        def collides(a, b):
            return bool(m.geom_contype[a] & m.geom_conaffinity[b] or
                        m.geom_contype[b] & m.geom_conaffinity[a])
        jaws = []
        for i, name in enumerate(w.names):
            if not m.geom_bodyid[i] or not m.geom_contype[i]:
                continue
            self.assertEqual(collides(i, m.geom("desk").id), name not in JAW_SIDE)
            self.assertEqual(collides(i, m.geom("desk_jaw_limit").id), name in JAW_SIDE)
            if name in JAW_SIDE:
                jaws.append(name)
                self.assertTrue(collides(i, m.geom("plate_L").id))
        self.assertCountEqual(jaws, JAW_SIDE)
        other = replace(task.scene, edge=.95, height=self.low + .07)
        self.assertTrue(World(replace(task, scene=other)).valid(self.q))

    def test_real_path_rechecks_use_same_geometry(self):
        scene = self.task.scene
        w = World(self.task)
        start = self.q.copy()
        start[0] += .003
        task = replace(self.task, scene=replace(scene, start=(*start, *scene.start[7:])))
        pose = Pose(task.scene.start, scene.openings)
        xyz, rot = w.fk(self.q)
        goal = replace(task, pyr=tuple(angles(Rotation.from_matrix(rot) * SDK_FROM_TOOL)))
        cm = (xyz - [0, 0, scene.height]) * 100
        route = parameterize([start, self.q], w.check)[0].scaled(50)
        self.assertEqual(review(goal, cm, route, pose), "checked")
        plan = proposal(goal, cm, route, "offline")
        job = PathJob(plan, task.scene, route.duration)
        np.testing.assert_allclose(job.direct_target(pose)[:7], self.q)
        cmd, _ = prepare(plan, task.scene, "offline", pose)
        np.testing.assert_allclose(cmd[-1, :7], self.q)
        pair = np.tile(pose.q[:14], (3, 1))
        pair[1, 1] += .002
        pair[2, :7] = self.q
        plan.update(waypoints=pair.tolist(), mode=parameterize(pair)[0].mode, side="both")
        cmd, _ = prepare_pair_route(plan, task.scene, pose)
        np.testing.assert_allclose(cmd[-1, :7], self.q)
