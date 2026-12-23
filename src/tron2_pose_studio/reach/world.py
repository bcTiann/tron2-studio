"""Frozen scene snapshot and independent OEM FK / contact validation."""

import itertools
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..client import PROTOCOL_JOINT_NAMES
from ..ik import _OEM_BOUNDS_RAD, _WRIST_TO_SDK_TCP_M
from ..prepare import OPENPI, PREPARE_PATHS
from ..gripper import allow_closed_pads, drive_from_opening
from ..self_collision import _CLAW_JOINTS, _SAMPLE_STEP_RAD
from ..tcp import SDK_FROM_TOOL
from .limits import Limits

READY = (*PREPARE_PATHS[OPENPI].arms[-1], 0.0, 0.0)
SLICES = {"left": slice(7), "right": slice(7, 14)}
TABLE_SIZE = (2.0, 4.0, 0.03)
CAM_SIZE = (0.042, 0.042, 0.023)
# Box envelope measured from the OEM wrist_roll_*_Link_cam bracket, in wrist coordinates.
PLATE = ((0.04245, 0.0, -0.07625), (0.1045, 0.045, 0.0141))
VERSION = 5
MAX_JAW_OVERLAP_M = 0.06
JAW_SIDE = {
    f"grasper_{side[0].upper()}_jaw_{finger}_Link": side
    for side in SLICES
    for finger in ("left", "right")
}
# Separate MuJoCo contact groups for rigid links and the four jaw meshes.
_RIGID_TABLE = 1 << 20
_JAW_TABLE = 1 << 21


def quat(r):
    return Rotation.from_matrix(r).as_quat(scalar_first=True)


@dataclass(frozen=True)
class Scene:
    xml: str
    urdf: str
    cameras: tuple
    height: float = -0.48
    edge: float = 0.246
    start: tuple = READY
    openings: tuple = (50.0, 50.0)

    obstacles: tuple = ()
    table_size: tuple = TABLE_SIZE  # lengths along base X, Y, Z (m)
    table_y: float = 0.0  # lateral centre in base_Link (m)

    table_enabled: bool = True
    table_yaw: float = 0.0  # radians about base Z; edge is the normal distance from Base

    @property
    def table_center(self):
        length, _, thickness = self.table_size
        c, s = np.cos(self.table_yaw), np.sin(self.table_yaw)
        x = self.edge + length / 2
        return (float(c * x - s * self.table_y), float(s * x + c * self.table_y), self.height - thickness / 2)

    @property
    def table_bounds_cm(self):
        length, width, _ = self.table_size
        bounds = (self.edge, self.edge + length, self.table_y - width / 2, self.table_y + width / 2)
        return tuple(round(v * 100, 9) for v in bounds)

    def above_table(self, x, y, z):
        x0, x1, y0, y1 = self.table_bounds_cm
        c, s = np.cos(self.table_yaw), np.sin(self.table_yaw)
        u, v = x * c + y * s, -x * s + y * c
        return ((u >= x0) & (u <= x1), (v >= y0) & (v <= y1), (z >= 0) & self.table_enabled)

    @classmethod
    def load(cls, xml, cal):
        mounts = []
        for side in SLICES:
            if getattr(cal, "cameras", None):
                optical = cal.cameras[side + "_wrist"].mount_cv
                # D405 optical origin to case centre, CV axes.
                center = optical[:3, 3] + optical[:3, :3] @ [0.009, 0, -0.0078]
                rotation = optical[:3, :3]
            else:
                center = (0.073195, 0.0, -0.089676)
                rotation = Rotation.from_euler("y", 15, degrees=True).as_matrix()
            mounts.append((tuple(center), tuple(quat(rotation))))
        return cls(str(xml), str(cal.provenance["urdf"]["path"]), tuple(mounts))


@dataclass(frozen=True)
class Task:
    scene: Scene
    side: str = "left"
    j7: float = 87.0
    pyr: tuple = (45.0, 0.0, 0.0)
    offset: float = 42.0
    power: int = 14
    limits: Limits | None = None
    jaw_overlap_m: float = 0.0
    sim_single_arm: bool = False

    @property
    def stationary_contacts(self):
        if not self.sim_single_arm:
            return ()
        return _stationary_contacts(self.scene, self.side, self.jaw_overlap_m)

    def __post_init__(self):
        if not 0 <= self.jaw_overlap_m <= MAX_JAW_OVERLAP_M:
            raise ValueError("Invalid jaw overlap")
        if self.side not in SLICES or not 0 <= self.j7 <= 180 or self.power not in (14, 19):
            raise ValueError("Invalid experiment")
        if not np.isfinite([*self.pyr, self.offset]).all():
            raise ValueError("Non-finite target")

    @property
    def bounds(self):
        if self.limits:
            return self.limits.arm(self.side)
        box = np.array(_OEM_BOUNDS_RAD[self.side])
        if self.j7 != 43:
            box[:, 6] = np.deg2rad([-self.j7, self.j7])
        return box

    @property
    def wrist(self):
        return self.limits.wrist if self.limits else None

    @cached_property
    def goal(self):
        p, y, r = self.pyr
        return (Rotation.from_euler("ZYX", [y, p, r], degrees=True) * SDK_FROM_TOOL.inv()).as_matrix()

    @cached_property
    def shift(self):
        return -self.offset * 0.001 * self.goal[:, 2]

    def target(self, cm):
        return np.asarray(cm) * 0.01 + [0, 0, self.scene.height]

    @property
    def start(self):
        return np.array(self.scene.start[SLICES[self.side]])


def samples(path, step=_SAMPLE_STEP_RAD):
    yield np.asarray(path[0])
    for a, b in itertools.pairwise(path):
        n = max(1, int(np.ceil(np.max(np.abs(np.subtract(a, b))) / step)))
        yield from np.linspace(a, b, n + 1)[1:]


@lru_cache(4)
def model(
    xml, cameras, table_center, table_size, height, obstacles=(), include_table=True,
    table_yaw=0.0, jaw_overlap_m=0.0, fixed_pairs=(),
):
    spec = mj.MjSpec.from_file(xml)
    allow_closed_pads(spec)
    spec.meshdir = str(Path(xml).resolve().parent.parent / "meshes")
    box = mj.mjtGeom.mjGEOM_BOX
    for letter, (center, rot) in zip("LR", cameras):
        wrist = spec.body(f"wrist_roll_{letter}_Link")
        wrist.add_geom(
            name="D405_" + letter, type=box, pos=center, quat=rot, size=np.array(CAM_SIZE) / 2, density=0
        )
        wrist.add_geom(name="plate_" + letter, type=box, pos=PLATE[0], size=np.array(PLATE[1]) / 2, density=0)
    if include_table:
        rotation = [np.cos(table_yaw / 2), 0, 0, np.sin(table_yaw / 2)]
        center = np.array(spec.body("base_Link").pos) + table_center
        half = np.array(table_size) / 2
        desk = spec.worldbody.add_geom(name="desk", quat=rotation, type=box, pos=center, size=half)
        if jaw_overlap_m:
            # A thin tabletop's contact.dist can measure escape through the
            # bottom or side. Put the jaw-only boundary exactly below the top
            # and extend it beyond the downward reach of the arm. Both the
            # Python and native solvers then use the same geometric threshold.
            for g in spec.geoms:
                if g.parent.name != "world" and (g.contype | g.conaffinity) & 1:
                    g.conaffinity |= _JAW_TABLE if g.parent.name in JAW_SIDE else _RIGID_TABLE
            desk.contype, desk.conaffinity = _RIGID_TABLE, 0
            spec.worldbody.add_geom(
                name="desk_jaw_limit", type=box, quat=rotation,
                pos=center + [0, 0, half[2] - jaw_overlap_m - 1.0],
                size=[half[0], half[1], 1.0], contype=_JAW_TABLE, conaffinity=0,
            )
    for i, obj in enumerate(obstacles):
        obj.install(spec, f"fixture_{i + 1}", height, np.array(spec.body("base_Link").pos))
    for a, b in fixed_pairs:
        spec.add_exclude(bodyname1=a, bodyname2=b)
    return spec.compile()


@lru_cache(8)
def _stationary_contacts(scene, side, jaw_overlap_m):
    """Only pre-existing pairs outside the moving subtree are invariant in single-arm IK."""
    # Inspect the unfiltered start. Neither the native solver nor the Python
    # validator may suppress any pair involving a descendant of the first joint.
    w = World(Task(scene, side=side, jaw_overlap_m=jaw_overlap_m))
    m, d = w.m, w.d
    mj.mj_fwdPosition(m, d)
    moving = np.zeros(m.nbody, dtype=bool)
    root = m.joint(PROTOCOL_JOINT_NAMES[SLICES[side]][0]).bodyid[0]
    for i in range(1, m.nbody):
        moving[i] = i == root or moving[m.body_parentid[i]]
    pairs = {}
    for c in d.contact:
        if w.ground in (c.geom1, c.geom2) or c.dist >= -1e-8:
            continue
        a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if moving[a] or moving[b]:
            continue
        names = (m.body(a).name, m.body(b).name)
        pairs[names] = max(pairs.get(names, 0.0), -float(c.dist))
    return tuple((a, b, depth) for (a, b), depth in pairs.items())


class World:
    def __init__(self, task, *, include_table=True):
        self.task = task
        scene = task.scene
        m = self.m = model(
            scene.xml,
            scene.cameras,
            scene.table_center,
            scene.table_size,
            scene.height,
            scene.obstacles,
            include_table and scene.table_enabled,
            scene.table_yaw,
            task.jaw_overlap_m if include_table and scene.table_enabled else 0.0,
            tuple((a, b) for a, b, _ in task.stationary_contacts),
        )
        d = self.d = mj.MjData(m)
        ids = np.array([m.joint(n).qposadr[0] for n in PROTOCOL_JOINT_NAMES])
        d.qpos[ids] = scene.start
        self.ids = ids[SLICES[task.side]]
        for letter, op in zip("LR", scene.openings, strict=True):
            for j, sgn in _CLAW_JOINTS:
                d.joint(f"grasper_{letter}_{j}_Joint").qpos[0] = drive_from_opening(op / 100) * sgn
        self.wrist = d.body(f"wrist_roll_{task.side[0].upper()}_Link")
        self.base = d.body("base_Link")
        self.tip = _WRIST_TO_SDK_TCP_M - [0, 0, task.offset * 0.001]
        self.lo, self.hi = task.bounds
        self.names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
        self.ground = m.geom("ground").id
        self.kernel = None
        self.failure = ""
        self.mindist = np.inf

    def fk(self, q):
        self.d.qpos[self.ids] = q
        mj.mj_kinematics(self.m, self.d)
        R = self.wrist.xmat.reshape(3, 3)
        return self.wrist.xpos - self.base.xpos + R @ self.tip, R.copy()

    def within(self, q):
        q = np.asarray(q)
        ok = ((q >= self.lo) & (q <= self.hi)).all(axis=-1)
        if self.task.wrist is not None:
            ok &= np.abs(q[..., 5:]).sum(axis=-1) <= self.task.wrist + 1e-12
        return ok

    def endpoint(self, q, xyz):
        if not self.within(q):
            return False
        pos, mat = self.fk(q)
        return (
            np.linalg.norm(pos - xyz) <= 0.0002
            and np.trace(mat.T @ self.task.goal) >= 1 + 2 * np.cos(np.deg2rad(0.02)) - 1e-10
        )

    def valid(self, q):
        if self.kernel:
            return self.kernel.check(self, q)
        if not self.within(q):
            self.failure = "limits"
            return False
        return self._collision_free(q)

    def check_entry(self, measured, goal, step):
        """Only a straight return from verified feedback into the convex joint envelope."""
        if not self.within(goal):
            self.failure = "limits"
            return False
        # The caller validated the complete feedback vector with planning_start().
        # A straight segment ending in bounds cannot increase any limit violation.
        return self.check_contacts(measured, goal, step)

    def _wrist_side(self, geom):
        # Follow the kinematic tree, including all gripper links, camera
        # mounts and unnamed mesh geoms. World/desk/fixtures have no wrist.
        body = self.m.geom_bodyid[geom]
        while body:
            for side in ("L", "R"):
                if body == self.m.body(f"wrist_yaw_{side}_Link").id:
                    return side
            body = self.m.body_parentid[body]
        return None

    def mount_exit_pairs(self, goal, cancel=None, *, expected=None):
        """Return the separating mount pairs or None for an invalid direct leg.

        Initial planning requires mount contact. Revalidation may start clear,
        but never with an additional contact. Keep all ordinary checks intact.
        """
        start = self.task.start
        goal = np.asarray(goal)
        if (goal.shape != start.shape or not np.isfinite(goal).all()
                or not self.within(start) or not self.within(goal)):
            return None
        columns = self.m.jnt_dofadr[np.searchsorted(self.m.jnt_qposadr, self.ids)]
        direction = goal - start
        initial = previous = None
        for q in samples([start, goal], .001):
            if cancel is not None and cancel.is_set():
                return None
            if previous == {}:
                if not self.valid(q):
                    return None
                continue
            self.d.qpos[self.ids] = q
            mj.mj_fwdPosition(self.m, self.d)
            depths = {}
            for c in self.d.contact:
                if self.ground in (c.geom1, c.geom2) or c.dist >= -1e-8:
                    continue
                a, b = c.geom1, c.geom2
                if self.names[b] == "base_Link":
                    a, b = b, a
                if self.names[a] != "base_Link" or self.names[b] not in (
                    "D405_R", "D405_L", "plate_R", "plate_L",
                ):
                    return None
                # Test instantaneous relative velocity along the contact normal
                # as well as the penetration across consecutive samples.
                jac = np.zeros((2, 3, self.m.nv))
                for i, geom in enumerate((c.geom1, c.geom2)):
                    mj.mj_jac(self.m, self.d, jac[i], None, c.pos, self.m.geom_bodyid[geom])
                if not c.frame[:3] @ (jac[1] - jac[0])[:, columns] @ direction > 0:
                    return None
                depths[a, b] = max(depths.get((a, b), 0.), -float(c.dist))
            if previous is None:
                initial = tuple(sorted(depths))
                if expected is None and not initial:
                    return None
                if expected is not None and (not expected or not set(initial).issubset(expected)):
                    return None
            elif any(k not in previous or depth > previous[k] + 1e-9 for k, depth in depths.items()):
                return None
            previous = depths
        return initial if not previous else None

    def _wrist_contacts(self, q):
        self.d.qpos[self.ids] = q
        mj.mj_fwdPosition(self.m, self.d)
        depths = {}
        for contact in self.d.contact:
            pair = tuple(sorted((contact.geom1, contact.geom2)))
            if self.ground in pair or contact.dist >= -1e-8:
                continue
            if {self._wrist_side(g) for g in pair} != {"L", "R"}:
                return None
            depths[pair] = max(depths.get(pair, 0.0), -contact.dist)
        return depths

    def separating_wrist_path(self, start, goal):
        """Require separation of all existing wrist pairs without any new contact."""
        start, goal = np.asarray(start), np.asarray(goal)
        if (start.shape != (7,) or goal.shape != (7,) or len(self.ids) != 7
                or not self.within(start) or not self.within(goal)):
            return False
        previous = None
        for q in samples([start, goal], 0.001):
            current = self._wrist_contacts(q)
            if current is None or (previous is None and not current):
                return False
            if previous is not None and any(
                pair not in previous or depth > previous[pair] + 1e-9
                for pair, depth in current.items()
            ):
                return False
            previous = current
        return not previous

    def exit_route(self, path):
        """Only the first straight segment may start in wrist contact."""
        return (len(path) >= 2 and self.separating_wrist_path(path[0], path[1])
                and self.check(path[1:], 0.005))

    def _exit_directions(self, start):
        # Relative point Jacobians give the separation speed along each
        # contact normal. Find a joint direction that opens all pairs.
        if not self._wrist_contacts(start):
            return
        rows = []
        for c in self.d.contact:
            if c.dist >= -1e-8 or self.ground in (c.geom1, c.geom2):
                continue
            jac = np.zeros((2, 3, self.m.nv))
            for i, g in enumerate((c.geom1, c.geom2)):
                mj.mj_jac(self.m, self.d, jac[i], None, c.pos, self.m.geom_bodyid[g])
            dofs = [self.m.joint(PROTOCOL_JOINT_NAMES[j]).dofadr[0]
                    for j in range(16)[SLICES[self.task.side]]]
            rows.append(c.frame[:3] @ (jac[1] - jac[0])[:, dofs])
        if rows:
            from scipy.optimize import LinearConstraint, minimize

            j = np.asarray(rows)
            fit = minimize(lambda x: x @ x, np.zeros(7), jac=lambda x: 2 * x,
                           constraints=LinearConstraint(j, .001, np.inf), method="SLSQP")
            for vector in (fit.x, j.sum(axis=0), *j):
                norm = np.max(np.abs(vector))
                if norm > 1e-10:
                    yield vector / norm
        yield from np.vstack((np.eye(7), -np.eye(7)))

    def wrist_exit(self):
        """Preview a short, single-arm separation independent of the TCP goal."""
        start = self.task.start
        if len(start) != 7 or self.valid(start):
            return None
        directions = list(self._exit_directions(start))
        if not directions:
            return None
        origin = self.fk(start)[0].copy()
        best = None
        for degrees in (2, 3, 4, 5, 6, 8, 10):
            for axis in directions:
                target = start + axis * np.deg2rad(degrees)
                if not self.valid(target) or not self.separating_wrist_path(start, target):
                    continue
                delta = self.fk(target)[0] - origin
                gap = self.clearance([target])
                score = (min(gap, .005), -np.linalg.norm(delta) + min(0, delta[2]))
                if best is None or score > best[0]:
                    best = score, target
            if best is not None and best[0][0] >= .005:
                break
        return None if best is None else best[1]

    def check_contacts(self, measured, goal, step):
        """Check geometry independently of the offline planning envelope."""
        return all(self._collision_free(q) for q in samples([measured, goal], step))

    def _collision_free(self, q):
        self.d.qpos[self.ids] = q
        mj.mj_fwdPosition(self.m, self.d)
        for c in self.d.contact:
            if self.ground in (c.geom1, c.geom2):
                continue
            self.mindist = min(self.mindist, c.dist)
            if c.dist < -1e-8:
                self.failure = f"{self.names[c.geom1]} / {self.names[c.geom2]}"
                return False
        return True

    def check(self, path, step=_SAMPLE_STEP_RAD):
        self.mindist = np.inf
        if self.kernel:
            parts = [np.asarray(path[:1])]
            for a, b in itertools.pairwise(path):
                n = max(1, int(np.ceil(np.max(np.abs(np.subtract(a, b))) / step)))
                parts.append(np.linspace(a, b, n + 1)[1:])
            return self.kernel.check(self, np.concatenate(parts))
        return all(self.valid(q) for q in samples(path, step))

    def clearance_model(self):
        """Measure gap to the actual desk, including permitted jaw contact."""
        from copy import copy

        m = copy(self.m)
        if "desk_jaw_limit" in self.names:
            m.geom_contype[m.geom("desk").id] |= _JAW_TABLE
        m.geom_margin[:] = 0.03
        return m

    def clearance(self, path):
        # Measure the moving arm against table, trunk, opposite arm and itself
        # with MuJoCo's native exclusions. Clamp distances beyond 30 mm.
        m = self.clearance_model()
        d = mj.MjData(m)
        d.qpos[:] = self.d.qpos
        cap = 0.03
        for q in samples(path, 0.02):
            d.qpos[self.ids] = q
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                if self.ground not in (c.geom1, c.geom2):
                    cap = min(cap, c.dist)
        return float(max(0, cap))
