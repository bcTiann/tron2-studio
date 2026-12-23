"""Rebuild and collision-check the selected Tron2 GUI trajectory without device I/O."""

import hashlib
import json
from dataclasses import replace

import numpy as np

from ..reach.limits import CURRENT, START_MARGIN, planning_start
from ..reach.world import SLICES, Task, World
from .timing import CHECK_STEP, parameterize

HZ = 300
START_RAD = START_MARGIN


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def proposal(task, cm, route, robot_id):
    require(task.limits == CURRENT and not task.scene.obstacles, "Unsupported scene or limits")
    require(route.vertices.shape[1] == 7, "Single arm only")
    return {
        "schema": "tron2.path.v2",
        "jaw_overlap_m": getattr(task, "jaw_overlap_m", 0.0),
        "robot": robot_id,
        "side": task.side,
        "pyr": list(task.pyr),
        "cm": list(cm),
        "offset": task.offset,
        "table": {
            "height_m": task.scene.height,
            "edge_m": task.scene.edge,
            "enabled": task.scene.table_enabled,
            "yaw_rad": task.scene.table_yaw,
        },
        "q": list(task.scene.start),
        "openings": list(task.scene.openings),
        "waypoints": route.vertices.tolist(),
        "mode": route.mode,
        "percent": route.percent,
    }


def encode(plan):
    return json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(plan):
    return hashlib.sha256(encode(plan)).hexdigest()[:16]


def grid(seconds):
    require(0 < seconds <= 600, "Expected a trajectory up to 600 seconds")
    return np.linspace(0, seconds, int(np.ceil(seconds * HZ)) + 1)


def prefix(route, degrees):
    """Stop at the first requested single-axis excursion, or at the actual end."""
    require(np.isfinite(degrees) and degrees > 0, "Expected positive trial excursion")
    radius = np.deg2rad(degrees)
    q0 = route.vertices[0]
    times = np.union1d(grid(route.duration), route.times)
    hits = np.flatnonzero(np.max(abs(route.sample(times)[0] - q0), axis=1) >= radius)
    if not hits.size:
        return route.sample(grid(route.duration))[0]
    i = hits[0]
    lo, hi = times[i - 1], times[i]
    for _ in range(32):
        mid = (lo + hi) / 2
        if np.max(abs(route.sample(mid)[0] - q0)) < radius:
            lo = mid
        else:
            hi = mid
    # The quintic time map has peak slope 1.875. Stretch time so it never
    # advances faster than the selected route, even when stopping mid-segment.
    u = grid(1.875 * lo) / (1.875 * lo)
    part = route.sample(lo * u**3 * (10 + u * (-15 + 6 * u)))[0]
    require(np.max(abs(part - q0)) <= radius + 1e-8, "Trial exceeds requested excursion")
    return part


def prepare(plan, scene, robot_id, pose, *, trial_deg=None, percent=None):
    require(
        plan["schema"] in ("tron2.path.v2", "tron2.prefix.v1") and plan["robot"] == robot_id,
        "Wrong device or schema",
    )
    require(not scene.obstacles, "Obstacle import is not supported")
    if plan["schema"] == "tron2.path.v2":
        edge, height = plan["table"]["edge_m"], plan["table"]["height_m"]
        require(np.isfinite([edge, height]).all(), "Invalid table")
        require(
            plan["table"].get("enabled", True) == scene.table_enabled
            and plan["table"].get("yaw_rad", 0.0) == scene.table_yaw,
            "Table changed. Replan.",
        )
        scene = replace(scene, edge=edge, height=height)
    q = np.asarray(plan["q"], dtype=float)
    require(q.shape == (16,) and np.isfinite(q).all(), "Invalid plan start")
    gap = float(max(abs(q - pose.q)))
    require(gap <= START_RAD, "Start changed by more than 1 degree. Replan from feedback.")
    require(len(plan["pyr"]) == len(plan["cm"]) == 3 and np.isfinite(plan["cm"]).all(), "Invalid target")
    require(2 <= len(plan["waypoints"]) <= 512, "Path size")
    # Recheck with the real inactive axes and measured openings, never the
    # stale values from export. No commands are sent to the grippers.
    arm = SLICES[plan["side"]]
    start = list(pose.q)
    start[arm] = planning_start(pose.q, CURRENT)[arm]
    actual = replace(scene, start=tuple(start), openings=pose.claws)
    task = Task(
        actual, plan["side"], pyr=tuple(plan["pyr"]), offset=plan["offset"], limits=CURRENT,
        jaw_overlap_m=plan.get("jaw_overlap_m", 0.0),
    )
    world = World(task)
    if not np.array_equal(pose.q[arm], task.start):
        require(world.check_entry(pose.q[arm], task.start, CHECK_STEP), "Start connection blocked")
    vertices = np.asarray(plan["waypoints"], dtype=float)
    require(
        vertices.shape == (len(vertices), 7) and np.allclose(vertices[0], q[arm], atol=1e-8, rtol=0),
        "Path start differs from export",
    )
    # Never lead back into the old overlap or round the separation waypoint.
    exit_move = trial_deg is None and plan["mode"] == "stops" and len(vertices) == 3 and not world.valid(task.start)
    if exit_move:
        vertices = vertices.copy()
        vertices[0] = task.start
        require(world.exit_route(vertices), "Wrist exit changed. Replan.")
    route, _ = parameterize(vertices, None if exit_move else world.check)
    require(
        route.mode == plan["mode"] and world.endpoint(vertices[-1], task.target(plan["cm"])),
        "Interpolation or endpoint changed",
    )
    if percent is None:
        percent = plan.get("percent", 10) if trial_deg is None else 10
    route = route.scaled(percent)
    full = route.sample(grid(route.duration))[0]
    if exit_move:
        # Both legs use monotone scalar progress. Check the transition
        # between consecutive transmitted samples across the first knot.
        split = np.searchsorted(grid(route.duration), route.times[1])
        require(split > 0 and world.check(full[split - 1:], CHECK_STEP), "Blocked after wrist exit")
    else:
        require(world.check(full, CHECK_STEP), "Route collision or model limit")
    if trial_deg is None:
        # Never jump onto a stored waypoint. Join it smoothly, then retain the
        # entire selected curve, including the original obstacle detour.
        if np.any(task.start != vertices[0]):
            join, _ = parameterize([task.start, vertices[0]])
            join = join.scaled(percent)
            lead = join.sample(grid(join.duration))[0]
            require(world.check(lead, CHECK_STEP), "Start connection blocked")
            part = np.vstack([lead[:-1], full])
        else:
            part = full
    else:
        part = prefix(route, trial_deg)
        part += task.start - part[0]
        require(world.check(part, CHECK_STEP), "Trial collision or model limit")
    commands = np.tile(np.asarray(pose.q, dtype=float), (len(part), 1))
    commands[:, arm] = part
    points = np.array([world.fk(row)[0] for row in part])
    commands.setflags(write=False)
    return commands, {
        "fingerprint": fingerprint(plan),
        "side": task.side,
        "scope": "full" if trial_deg is None else "trial",
        "percent": percent,
        "hz": HZ,
        "seconds": (len(part) - 1) / HZ,
        "frames": len(part),
        "start_gap_deg": round(float(np.rad2deg(gap)), 4),
        "offset_mm": task.offset,
        "table_edge_m": scene.edge,
        "table_height_m": scene.height,
        "max_axis_deg": round(float(np.rad2deg(np.max(abs(part - part[0])))), 5),
        "delta_deg": np.rad2deg(part[-1] - part[0]).round(5).tolist(),
        "grasp_delta_mm": ((points[-1] - points[0]) * 1000).round(4).tolist(),
        "max_grasp_mm": round(float(np.linalg.norm(points - points[0], axis=1).max() * 1000), 4),
    }
