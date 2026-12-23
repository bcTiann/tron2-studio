"""Portable, offline experiment inputs. No credentials, image data or trusted routes."""

import json
from dataclasses import asdict, replace

import numpy as np

from ..reach.limits import CURRENT, LEGACY, Limits
from ..reach.obstacles import Obstacle, geometry
from ..reach.world import Task, World
from .comparison import Reference
from .metrics import METRICS
from .scan import BITS, Layout
from .sequence import MAX_STEPS, Step
from .target import Target

SCHEMA = "tron2-gui/1"


def encode(t):
    cm, pyr = t.goal()
    return {"cm": cm, "pyr": pyr, "offset": t.offset, "pivot": t.pivot, "frame": t.frame}


def save(s, client):
    camera = client.camera
    job = s.survey
    return json.dumps(
        {
            "schema": SCHEMA,
            "profile": asdict(s.limits),
            "table": [s.scene.edge, s.scene.height],
            "start": s.scene.start,
            "openings": s.scene.openings,
            "side": s.side,
            "target": encode(s.target),
            "partner": encode(s.partner) if s.dual else None,
            "obstacles": [asdict(x) for x in s.scene.obstacles],
            "layout": asdict(job.grid),
            "reference": asdict(job.reference) if getattr(job, "reference", None) else None,
            "layer": job.options["layer"],
            "slices": job.options["slices"],
            "view": [np.asarray(v).tolist() for v in (camera.position, camera.look_at, camera.up_direction)],
            "steps": [asdict(x) for x in s.program.steps],
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def vec(values, n, bound=1000):
    if len(values) != n or not all(type(x) in (int, float) and abs(x) <= bound for x in values):
        raise ValueError
    return tuple(values)


def goal(item, height):
    t = Target(height)
    t.offset = vec([item["offset"]], 1)[0]
    t.edit([*vec(item["cm"], 3), *vec(item["pyr"], 3)])
    if item["pivot"] not in ("tcp", "grasp") or item["frame"] not in ("tool", "base", "table"):
        raise ValueError
    t.pivot = item["pivot"]
    t.reference(item["frame"])
    return t


def read_limits(spec):
    if spec["name"] == "custom":
        return Limits("custom", vec(spec["lower"], 16), vec(spec["upper"], 16), spec["wrist"])
    return {"current": CURRENT, "legacy": LEGACY}[spec["name"]]


def read_reference(doc):
    ref = doc.get("reference")
    if ref is None:
        return None
    spec = Reference("left", (0, 0, 0), 42, read_limits(ref["limits"]))
    return spec.edit([ref["side"], ref["pyr"], ref["offset"], "keep"])


def load(doc, scene):
    if (
        doc["schema"] not in (SCHEMA, "tron2-studio/1")
        or doc["table"] != [scene.edge, scene.height]
        or doc["side"] not in ("left", "right")
    ):
        raise ValueError
    limit = read_limits(doc["profile"])
    read_reference(doc)
    start = vec(doc["start"], 16)
    ops = vec(doc["openings"], 2, 100)
    if (
        not limit.accepts(start)
        or min(ops) < 0
        or len(doc["obstacles"]) > 20
        or len(doc["steps"]) > MAX_STEPS
    ):
        raise ValueError
    shapes = []
    for row in doc["obstacles"]:
        if len(row["vertices"]) > 4096:
            raise ValueError
        vertices = tuple(vec(x, 3, 0.500001) for x in row["vertices"])
        item = Obstacle(row["kind"], vec(row["center"], 3), vec(row["size"], 3), row["yaw"], vertices)
        if item.kind == "mesh":
            if len(vertices) < 4 or np.linalg.matrix_rank(np.array(vertices) - vertices[0]) < 3:
                raise ValueError
            geometry(item)
        shapes.append(item)
    scene = replace(scene, obstacles=tuple(shapes), start=start, openings=ops)
    World(Task(scene, limits=limit))
    targets = [
        goal(doc["target"], scene.height),
        goal(doc["partner"], scene.height) if doc["partner"] else None,
    ]
    steps = [Step(x["kind"], x["side"], tuple(x["values"]), x["offset"]) for x in doc["steps"]]
    g = doc["layout"]
    yaw = g.get("yaw", False)
    if type(yaw) != bool or (yaw and (g["space"] == "point" or g["analysis"] or g["comparison"] or not g["paths"])):
        raise ValueError
    layer = doc["layer"]
    if layer not in (*METRICS, *BITS) or any(type(g[k]) != bool for k in ("comparison", "paths", "analysis")):
        raise ValueError
    if (
        g["analysis"] != (layer in METRICS)
        or g["analysis"]
        and (g["paths"] or g["comparison"])
        or layer == "C"
        and not g["paths"]
    ):
        raise ValueError
    layout = Layout(
        space=g["space"],
        steps=vec(g["steps"], 3),
        low=vec(g["low"], 3),
        high=vec(g["high"], 3),
        analysis=g["analysis"],
        paths=g["paths"],
        comparison=g["comparison"],
        yaw=yaw,
    )
    slices = tuple(doc["slices"])
    if len(slices) > 3 or not all(type(x) == int and 0 <= x < 3 for x in slices):
        raise ValueError
    pos, look, up = [np.array(vec(row, 3, 100.0)) for row in doc["view"]]
    if np.linalg.norm(np.cross(pos - look, up)) < 1e-7:
        raise ValueError
    return scene, limit, targets, steps, layout, slices, (pos, look, up)


def restore(s, doc, client):
    scene, limit, targets, steps, layout, slices, view = load(doc, s.scene)
    s.scene = scene
    s.side = doc["side"]
    s.selected = 0 if s.side == "left" else 7
    s.target, s.partner = targets
    s.dual = s.partner is not None
    s.limits = limit
    if limit.name == "custom":
        s.custom = limit
    s.source = "edited"
    s.previous = None
    s.dragging = False
    s.scenery.focus = -1
    s.scenery.paint(scene)
    s.program.steps = steps
    s.program.invalidate(0)
    survey = s.survey
    survey.stop()
    survey.job = None
    survey.grid = layout
    survey.reference = read_reference(doc)
    survey.options.update(layer=doc["layer"], slices=slices)
    survey.show_box = False
    survey.editing = None
    if layout.space != "point":
        survey.spacing[layout.space] = layout.steps
        survey.locks[layout.space] = len(set(layout.steps[: 2 if layout.space == "xy" else 3])) == 1
    s.invalidate()
    client.camera.position, client.camera.look_at, client.camera.up_direction = view
