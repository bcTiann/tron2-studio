"""Fixed arm goals for Tron2 GUI. Preserve head and grippers throughout the move."""

from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from ..prepare import OPENPI, PARK, PARK_RAD, PREPARE_PATHS
from ..reach.limits import CURRENT, planning_start
from ..reach.planning import BUDGETS, search
from ..reach.world import SLICES, Task, World, samples
from .desk_lift import check_lift, lift_path
from .dual import PairWorld
from .timing import CHECK_STEP, parameterize
from .trial_plan import HZ, START_RAD, grid, require

PARKED, SPREAD, READY = PREPARE_PATHS[OPENPI].arms
GOALS = {"prepare": READY, "park": tuple(PARK_RAD)}


def point(scene, side, q, offset):
    world = World(Task(scene, side, offset=offset, limits=CURRENT))
    return world.fk(np.asarray(q)[SLICES[side]])[0]


def choose_path(scene, name, cancel, include_table=True, *, limits=None, via=None):
    start = np.asarray(scene.start[:14])
    # Only the simulator supplies a custom target profile. The controller
    # decides whether to accept fixed hardware MoveJ targets.
    world = PairWorld(Task(scene, limits=limits or CURRENT), include_table=include_table)
    # A preset can leave an existing finger contact. Plan the rest with the
    # original desk at its real height, starting at the fully clear waypoint.
    lift = lift_path(world, start, scene.height)
    if len(lift) > 1:
        if cancel.is_set():
            raise ValueError("Cancelled")
        scene = replace(scene, start=(*lift[-1], *scene.start[14:]))
        world = PairWorld(Task(scene, limits=limits or CURRENT), include_table=include_table)
    moves = _moves(scene, name, world.task.start)
    require(moves, "Already at pose")
    if limits is not None:
        require(all(world.within(move.goal) for move in moves), "Outside profile")
    path = _from_clear(scene, world, moves, cancel, include_table, via)
    return [*lift[:-1], *path], len(lift) - 1


def _moves(scene, name, start):
    """Use the same feedback-dependent stages as the original pendant."""
    ref = PREPARE_PATHS[OPENPI if name == "prepare" else PARK]
    tcp = None
    if ref.needs_tcp(start):
        tcp = SimpleNamespace(
            left_pos=point(scene, "left", start, 0), right_pos=point(scene, "right", start, 0)
        )
    return ref.plan(start, tcp)


def _from_clear(scene, world, moves, cancel, include_table, via):
    path = [world.task.start]
    # Only plan *between* prescribed stops. A clear shortcut to the final
    # posture must never replace the retract or spread stage.
    for move in moves:
        if cancel.is_set():
            raise ValueError("Cancelled")
        start, goal = path[-1], np.asarray(move.goal)
        require(world.check_contacts(goal, goal, CHECK_STEP), "Goal collision: " + world.failure)
        if world.check_contacts(start, goal, CHECK_STEP):
            path.append(goal)
        elif (
            via is not None
            and world.check_contacts(start, via, CHECK_STEP)
            and world.check([via, goal], CHECK_STEP)
        ):
            path.extend([via, goal])
        else:
            path.extend(_detour(scene, world, start, goal, cancel, include_table)[1:])
    return path


def _detour(scene, world, start, goal, cancel, include_table):
    if not np.array_equal(start, world.task.start):
        scene = replace(scene, start=(*start, *scene.start[14:]))
        world = PairWorld(Task(scene, limits=world.limits), include_table=include_table)
    require(world.within(goal), "Outside profile")
    # OMPL needs an in-domain seed. When necessary, join the first
    # in-domain point on the approach before searching for a detour.
    prefix = []
    if not world.within(start):
        entry = next(q for q in samples([start, goal], CHECK_STEP) if world.within(q))
        require(world.check_contacts(start, entry, CHECK_STEP), "Approach collision: " + world.failure)
        prefix = [start]
        scene = replace(scene, start=(*entry, *scene.start[14:]))
        world = PairWorld(Task(scene, limits=world.limits), include_table=include_table)
    paths, _, _, _ = search(world, [goal], BUDGETS, cancel=cancel)
    require(paths, "No clear path found")
    segment = [world.task.start, *paths[0][0][1:-1], goal]
    require(world.check(segment, CHECK_STEP), "Path collision")
    return [*prefix, *segment]


def preset_plan(scene, name, percent, offset, cancel, include_table=True):
    path, lifts = choose_path(scene, name, cancel, include_table)
    route = parameterize(path)[0].scaled(percent)
    distance = [
        float(
            100 * np.linalg.norm(point(scene, side, path[-1], offset) - point(scene, side, path[0], offset))
        )
        for side in ("left", "right")
    ]
    plan = {
        "schema": "tron2.quick.v1",
        "name": name,
        "lift_segments": lifts,
        "include_table": include_table,
        "side": "both",
        "q": list(scene.start),
        "waypoints": route.vertices.tolist(),
        "percent": percent,
        "offset": offset,
    }
    return plan, {
        "action": name,
        "side": "both",
        "distance": distance,
        "seconds": route.duration,
        "percent": percent,
        "segments": len(route.vertices) - 1,
    }


def checked_preset(plan, scene):
    """Reject a stale shortcut even when it would dispatch as a single MoveJ."""
    path = np.array(plan["waypoints"], dtype=float)
    require(
        path.ndim == 2 and path.shape[1] == 14 and len(path) >= 2 and np.isfinite(path).all(),
        "Invalid preset path",
    )
    require(np.allclose(path[-1], GOALS[plan["name"]], atol=1e-7, rtol=0), "Preset goal changed")
    require(np.allclose(path[0], plan["q"][:14], atol=1e-8, rtol=0), "Preset start changed")
    lifts = plan.get("lift_segments", 0)
    require(0 <= lifts < len(path) - 1, "Invalid lift")
    moves = _moves(scene, plan["name"], path[lifts])
    require(moves, "Already at pose")
    remaining = iter(path[lifts + 1:])
    for move in moves:
        require(
            any(np.allclose(q, move.goal, atol=1e-8, rtol=0) for q in remaining),
            "Missing preset stage: " + move.label,
        )
    return path


def preset_samples(route):
    """Sample each stop-to-stop segment at 300 Hz, including every knot exactly once."""
    require(0 < route.duration <= 600, "Expected a trajectory up to 600 seconds")
    knots = route.times
    counts = np.ceil(np.diff(knots) * HZ).astype(int)
    indices = np.r_[0, np.cumsum(counts)]
    parts = [np.linspace(a, b, n, endpoint=False) for (a, b), n in zip(pairwise(knots), counts)]
    times = np.concatenate([*parts, knots[-1:]])
    rows = route.sample(times)[0]
    rows[indices] = route.vertices
    return times, rows


def prepare_preset(plan, scene, pose):
    path = checked_preset(plan, scene)
    require(np.max(abs(np.subtract(pose.q, plan["q"]))) <= START_RAD, "Start changed. Replan.")
    path[0] = pose.q[:14]
    actual = replace(scene, start=pose.q, openings=pose.claws)
    world = PairWorld(Task(actual, limits=CURRENT), include_table=plan["include_table"])
    route = parameterize(path)[0].scaled(plan["percent"])
    times, q = preset_samples(route)
    # Recheck the actual commanded interpolation. Only a planned vertical
    # exit may start in contact. The original first preset leg can enter
    # the planning profile from measured joints outside its envelope.
    lifts = plan.get("lift_segments", 0)
    require(0 <= lifts < len(route.vertices) - 1, "Invalid lift")
    begin, first = np.searchsorted(times, route.times[lifts : lifts + 2])
    if lifts:
        check_lift(world, np.vstack([q[:begin], route.vertices[lifts]]), actual.height)
    leg = np.vstack([route.vertices[lifts], q[begin:first], route.vertices[lifts + 1]])
    for a, b in pairwise(leg):
        require(world.check_contacts(a, b, CHECK_STEP), "Preset blocked: " + world.failure)
    require(
        world.check(np.vstack([route.vertices[lifts + 1], q[first:]]), CHECK_STEP),
        "Preset blocked: " + world.failure,
    )
    commands = np.tile(pose.q, (len(q), 1))
    commands[:, :14] = q
    commands.setflags(write=False)
    return commands, {"frames": len(q), "seconds": route.duration, "percent": route.percent}


def prepare_pair_route(plan, scene, pose):
    """Rebuild the reviewed 14-axis detour. Retain its original knots and head feedback."""
    path = np.asarray(plan["waypoints"], dtype=float)
    require(
        path.ndim == 2 and path.shape[1] == 14 and len(path) > 2 and np.isfinite(path).all(),
        "Invalid pair route",
    )
    require(np.allclose(path[0], plan["q"][:14], atol=1e-8, rtol=0), "Wrong pair start")
    require(np.max(abs(np.subtract(pose.q, plan["q"]))) <= START_RAD, "Start changed. Replan.")
    q = planning_start(pose.q, CURRENT)[:14]
    actual = replace(scene, start=pose.q, openings=pose.claws)
    world = PairWorld(Task(actual, limits=CURRENT, jaw_overlap_m=plan.get("jaw_overlap_m", 0.0)))
    require(world.check_entry(pose.q[:14], q, CHECK_STEP), "Start connection blocked")
    route = parameterize(path, world.check)[0].scaled(plan["percent"])
    require(route.mode == plan["mode"], "Pair interpolation changed")
    rows = route.sample(grid(route.duration))[0]
    if not np.array_equal(q, path[0]):
        lead = parameterize([q, path[0]])[0].scaled(route.percent)
        rows = np.vstack([lead.sample(grid(lead.duration))[0][:-1], rows])
    require(world.check(rows, CHECK_STEP), "Pair path blocked")
    commands = np.tile(pose.q, (len(rows), 1))
    commands[:, :14] = rows
    commands.setflags(write=False)
    return commands, {"frames": len(rows), "percent": route.percent, "seconds": (len(rows) - 1) / HZ}
