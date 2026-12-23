"""Batched IK on a Tron2 GUI snapshot. Collision scratch is reused serially per request."""

import os
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from coupled import CoupledLM, R
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.types import GoalToolPose, JointState, Pose
from native import indices, integer, library, ptr, vec
from obstacles import Obstacle
from scipy.spatial.transform import Rotation
from shared import Bank, model


def gpu(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32).contiguous()


def create(b, k, c, letter):
    N = c["names"].tolist()
    cfg = InverseKinematicsCfg.create(
        robot={
            "robot_cfg": {
                "kinematics": {
                    "format_version": 2.0,
                    "urdf_path": os.path.abspath(letter + ".urdf"),
                    "asset_root_path": os.getcwd(),
                    "base_link": "base_Link",
                    "tool_frames": [letter + "_ee_link"],
                    "cspace": {
                        "joint_names": N,
                        "default_joint_position": c["start"].tolist(),
                        "null_space_weight": [1.0] * 7,
                        "cspace_distance_weight": [1.0] * 7,
                        "max_acceleration": 30.0,
                        "max_jerk": 500.0,
                    },
                }
            }
        },
        num_seeds=k,
        seed_solver_num_seeds=k,
        max_batch_size=b,
        position_tolerance=0.00015,
        orientation_tolerance=0.0003,
        self_collision_check=False,
        load_collision_spheres=False,
        use_cuda_graph=True,
        random_seed=287,
    )
    return InverseKinematics(cfg)


def goals(a, letter):
    return GoalToolPose.from_poses(
        {letter + "_ee_link": Pose(position=gpu(a[:, :3]), quaternion=gpu(a[:, 3:]))},
        num_goalset=1,
    )


def tuples(a):
    if isinstance(a, list):
        return tuple(tuples(x) for x in a)
    return a


@lru_cache(2)
def scene(cameras, center, size, height, objects, enabled, yaw, jaw, pairs):
    m = model(
        "xml/robot_grasper.xml",
        cameras,
        center,
        size,
        height,
        objects,
        enabled,
        yaw,
        jaw,
        pairs,
    )
    pool = [mj.MjData(m) for _ in range(16)]
    return m, pool, (ptr * len(pool))(*[d._address for d in pool])


class Geometry:
    def __init__(self, c, letter):
        self.c = c
        self.letter = letter
        self.lib = library()
        self.fkm = mj.MjModel.from_binary_path(letter + ".mjb")
        self.fkd = mj.MjData(self.fkm)
        self.lo, self.hi = c["lo"], c["hi"]
        self.lib.batch_endpoints.argtypes = [
            ptr,
            ptr,
            integer,
            indices,
            integer,
            integer,
            integer,
            vec,
            vec,
            vec,
            vec,
            indices,
            integer,
            indices,
            indices,
        ]
        self.lib.batch_endpoints.restype = None

    def sync(self, req):
        c = self.c
        if (
            req["xml"] != str(c["xml"])
            or req["urdf"] != str(c["urdf"])
            or not np.array_equal(req["bounds"], [self.lo, self.hi])
            or req["wrist"] != R
        ):
            raise ValueError("Tron2 GUI model or profile mismatch")
        objects = tuple(Obstacle(**{k: tuples(v) for k, v in o.items()}) for o in req["objects"])
        self.world, self.pool, self.ptrs = scene(*tuples(req["scene"]), objects, *tuples(req["contact"]))
        w = self.world
        ids = np.array([w.joint(n).qposadr[0] for n in c["names"]], np.int32)
        if ids.tolist() != req["ids"] or w.nq != len(req["qpos"]):
            raise ValueError("Joint order mismatch")
        for d in self.pool:
            d.qpos[:] = req["qpos"]
        self.meta = (
            ids,
            w.geom("ground").id,
            w.body("wrist_roll_" + self.letter + "_Link").id,
            w.body("base_Link").id,
            np.array(req["tip"], float),
        )

    def fk(self, q):
        pos = np.empty((len(q), 3))
        self.lib.scan_fk(
            self.fkm._address,
            self.fkd._address,
            int(self.c["first"]),
            int(self.c["site"]),
            np.ascontiguousarray(q),
            len(q),
            pos,
        )
        return pos

    @lru_cache(4)  # noqa: B019 - two process-lifetime arm instances
    def bank(self, orientation, shift, power):
        group = Bank()
        group.kernel = self
        group.lo, group.hi, group.axes = self.lo, self.hi, self.c["axes"]
        group.task = SimpleNamespace(
            power=power,
            wrist=R,
            goal=np.array(orientation).reshape(3, 3),
            shift=np.array(shift),
        )
        group.bank()
        return group

    def verify(self, xyz, rotation, q, flag):
        # Compare with double precision limits, prior to MuJoCo and dedup.
        rows, cols = np.nonzero(flag)
        angles = q[rows, cols].astype(float)
        assert np.isfinite(angles).all()
        assert np.all(np.abs(angles[:, 5:]).sum(-1) <= R)
        ok = ((angles >= self.lo) & (angles <= self.hi)).all(-1)
        rows, angles = rows[ok], angles[ok]
        starts = np.searchsorted(rows, np.arange(len(xyz) + 1)).astype(np.int32)
        status = np.ones(len(rows), np.int32)
        pairs = np.empty((len(rows), 2), np.int32)
        self.lib.batch_endpoints(
            self.world._address,
            self.ptrs,
            len(self.pool),
            *self.meta,
            np.ascontiguousarray(rotation),
            np.ascontiguousarray(xyz),
            angles,
            starts,
            len(xyz),
            status,
            pairs,
        )
        return (
            rows[status > 0],
            angles[status > 0].astype("<f4"),
            np.unique(rows[status != 0]),
        )


class Scan:
    def __init__(self, letter):
        self.letter = letter
        c = dict(np.load(letter + ".npz"))
        self.geo = Geometry(c, letter)
        torch.manual_seed(287)
        self.models = {}
        for k, steps in [(64, 24), (256, 32)]:
            model = create(128, k, c, letter)
            model.config.exit_early = True
            model.config.exit_early_batch_success_threshold = 0.0
            model.seed_ik_solver = CoupledLM(
                replace(
                    model.seed_ik_solver.config,
                    max_iterations=steps,
                    inner_iterations=steps,
                    joint_limit_margin=1.2e-7,
                )
            )
            self.models[k] = model
            if k == 64:
                self.fill = model.seed_ik_solver.act_sample_gen.get_samples(k, bounded=True).cpu().numpy()

            else:
                # Fixed, disjoint low-discrepancy block for the retry pass.
                extra = model.seed_ik_solver.act_sample_gen.get_samples(576, bounded=True)
                self.retry = extra[64:320].cpu().numpy().copy()
                self.retry2 = extra[320:].cpu().numpy().copy()
        self.deep = False
        self.auto = self.fill.copy()
        self.auto[-1] = c["start"]

    def solve(self, targets, k, seeds=None):
        if seeds is None:
            series = self.auto if k == 64 else self.retry
            seeds = np.broadcast_to(series, (len(targets), k, 7)).copy()

        result_q, result_f = [], []
        for i in range(0, len(targets), 128):
            b = targets[i : i + 128]
            a = None if seeds is None else gpu(seeds[i : i + 128])
            result = self.models[k].solve_pose(goals(b, self.letter), seed_config=a, return_seeds=k)
            result_q.append(result.js_solution.position.view(len(b), k, 7).detach().clone())
            result_f.append(result.success.view(len(b), k).clone())
        return torch.cat(result_q).cpu().numpy(), torch.cat(result_f).cpu().numpy()

    def warm(self):
        c = self.geo.c
        js = JointState.from_position(gpu(c["samples"]), joint_names=c["names"].tolist())
        actual = self.models[64].compute_kinematics(js).tool_poses.to_dict()[self.letter + "_ee_link"]
        pos = actual.position.cpu().numpy().reshape(-1, 3)
        rot = Rotation.from_quat(actual.quaternion.cpu().numpy().reshape(-1, 4), scalar_first=True)
        ref = c["poses"]
        dp = np.linalg.norm(pos - ref[:, :3], axis=1).max()
        dr = (rot.inv() * Rotation.from_quat(ref[:, 3:], scalar_first=True)).magnitude().max()
        print("FK", self.letter, dp, dr, flush=True)
        if dp > 2e-5 or dr > np.deg2rad(0.002):
            raise RuntimeError("FK mismatch")
        for k in self.models:
            self.solve(ref, k)

    def grid(self, req):
        start = perf_counter()
        self.geo.sync(req)
        bank = self.geo.bank(tuple(req["goal"]), tuple(req["shift"]), req["power"])
        shape = req["shape"]
        idx = np.asarray(req["index"], dtype=np.int64)
        cm = np.round(np.stack(np.unravel_index(idx, shape), -1) * req["steps"] + req["low"], 8)
        xyz = cm * 0.01 + [0.0, 0.0, req["scene"][3]]
        rot = bank.task.goal
        ids = np.flatnonzero(
            np.linalg.norm(xyz + req["delta"] - req["origin"], axis=1) <= req["radius"] + 1e-12
        )
        poses = np.empty((len(ids), 7))
        poses[:, :3] = xyz[ids] - bank.task.shift
        poses[:, 3:] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        seeds = np.broadcast_to(self.fill, (len(ids), 64, 7)).copy()
        if len(bank.q) and len(ids):
            k = min(64, len(bank.q))
            _, near = bank.tree.query(xyz[ids], k=list(range(1, k + 1)), workers=4)
            neighbors = np.ascontiguousarray(near, dtype=np.int64)
            groups = np.ascontiguousarray(bank.groups, dtype=np.int64)
            mate = np.ascontiguousarray(bank.mate, dtype=np.int64)
            joint_bank = np.ascontiguousarray(bank.q, dtype=np.float64)
            gather = self.geo.lib.gather
            gather.argtypes = [ptr, integer, integer, ptr, ptr, vec, ptr]
            gather.restype = None
            gather(
                neighbors.ctypes.data,
                len(ids),
                k,
                groups.ctypes.data,
                mate.ctypes.data,
                joint_bank,
                seeds.ctypes.data,
            )
            if getattr(self, "check_seeds", False):
                for i, j in enumerate(ids):
                    original = np.array(list(bank.seeds(xyz[j])), np.float32)
                    assert np.array_equal(seeds[i, : len(original)], original)
                    assert np.array_equal(seeds[i, len(original) :], self.fill[len(original) :])
        return self.run(start, xyz, np.broadcast_to(rot, (len(xyz), 3, 3)), poses, ids, seeds)

    def run(self, start, xyz, rotations, poses, ids, seeds):
        stage = [start, perf_counter()]
        counts = np.zeros(len(xyz), "<u2")
        rows = []
        qs = []
        feasible = np.zeros(len(xyz), np.uint8)
        first = 0
        active = np.arange(len(ids))
        rounds = [64, 256, 256] if self.deep else [64, 256]
        attempt_counts = []
        for attempt, k in enumerate(rounds):
            attempt_counts.append(len(active))
            if not len(active):
                stage.extend([perf_counter()] * 2)
                continue
            a = ids[active]
            initial = seeds if attempt == 0 else None
            if attempt == 2:
                initial = np.broadcast_to(self.retry2, (len(active), k, 7)).copy()
            q, f = self.solve(poses[active], k, initial)
            stage.append(perf_counter())
            r, v, found = self.geo.verify(xyz[a], rotations[a], q, f)
            feasible[a[found]] = 1
            rows.append(a[r])
            qs.append(v)
            counts[a] = np.bincount(r, minlength=len(a))
            if k == 64:
                first = int(np.count_nonzero(counts))
            active = np.flatnonzero(counts[ids] == 0)
            stage.append(perf_counter())
        if qs:
            angles = np.concatenate(qs)[np.argsort(np.concatenate(rows), kind="stable")]
        else:
            angles = np.empty((0, 7), "<f4")
        stage.append(perf_counter())
        return (
            feasible,
            counts,
            angles,
            {
                "attempts": attempt_counts,
                "inside": len(ids),
                "first": first,
                "retried": len(ids) - first,
                "final": int(np.count_nonzero(counts)),
                "solutions": len(angles),
                "ms": (np.diff(stage) * 1000).round(3).tolist(),
            },
        )
