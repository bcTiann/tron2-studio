"""Viser map layers. Every pick refers to an evaluated sample, never an interpolant."""

from itertools import product

import numpy as np
import trimesh

from .scan import BITS, DONE, UNKNOWN

TEAL = (0, 195, 123)
ORANGE = (255, 68, 0)
BLUE = (20, 72, 255)
GRAY = (70, 92, 118)
VIOLET = (165, 34, 251)


def shell(mask, grid, height):
    """Only exposed faces of occupied cells. Preserve holes and disconnected islands."""
    volume = mask.reshape(grid.shape)
    vertices = []
    triangles = []
    n = 0
    for axis in range(3):
        edges = np.diff(volume.astype(np.int8), axis=axis, prepend=0, append=0)
        ids = np.argwhere(edges != 0)
        if not len(ids):
            continue
        sign = edges[tuple(ids.T)]
        corners = np.roll(np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]), axis, axis=1)
        v = (ids[:, None, :] + corners - 0.5) * grid.steps + grid.low
        v[sign > 0] = v[sign > 0, ::-1]
        vertices.append(v.reshape(-1, 3))
        triangles.append((np.arange(len(ids))[:, None] * 4 + n + [0, 1, 2, 0, 2, 3]).reshape(-1, 3))
        n += len(ids) * 4
    if not n:
        return None
    return np.vstack(vertices) * 0.01 + [0, 0, height], np.vstack(triangles)


class MapView:
    def __init__(self, api, post):
        self.api = api
        self.post = post
        self.parts = []
        self.signature = None
        self.box = None
        self.draw_id = 0
        self.camera_points = []
        self.samples = None
        self.viewport_heights = {}

        @api.on_click()
        def click(e):
            # Viser emits a scene click only when the gizmo did not capture the drag.
            snapshot = self.samples
            if snapshot is None:
                return
            job, points, centers, radius, handle = snapshot
            if not handle.visible:
                return
            cam = e.client.camera
            # Viser reports physical pixels. The hit radius is in CSS pixels.
            height = self.viewport_heights.get(str(e.client_id), cam.image_height)
            scale = 2 * np.tan(cam.fov / 2) / max(height, 1)
            i = sample_hit(centers, radius, e.ray_origin, e.ray_direction, scale)
            if i is not None and self.samples is snapshot:
                self.post("sample", (job, tuple(points[i])))

        self.corners = []
        self.box_key = None
        self.drawn = 0
        self.scale = None
        self.visible = 0
        self.slice_cm = []
        for i in range(2):
            ctrl = api.add_transform_controls(
                f"/bounds/{i}", visible=False, scale=0.11, disable_rotations=True, depth_test=False
            )
            self.corners.append(ctrl)

            @ctrl.on_update
            async def change(evt, i=i):
                self.post("corner", (i, evt.phase, tuple(evt.target.position)))

    def bounds(self, region, height, editing):
        key = (region, height)
        if self.box_key == key:
            return
        self.box_key = key
        if self.box:
            self.box.remove()
            self.box = None
        for ctrl in self.corners:
            ctrl.visible = region is not None
        if region is None:
            return
        lo, hi = np.array(region) * 0.01 + [0, 0, height]
        for i, ctrl in enumerate(self.corners):
            if editing != i:
                ctrl.position = (lo, hi)[i]
        bits = np.array(list(product((0, 1), repeat=3)))
        corners = lo + bits * (hi - lo)
        edges = np.array([[corners[i], corners[i ^ j]] for i in range(8) for j in [1, 2, 4] if not i & j])
        self.box = self.api.add_line_segments(
            "/bounds/wire", edges, (167, 193, 226), thickness=1.3, thickness_units="screen"
        )

    def paint(self, job, cm, options):
        slices = options["slices"] if job and job.layout.space == "xyz" else ()
        nearest = job.layout.nearest(cm) if slices else ()
        where = tuple((i, nearest[i]) for i in slices)
        sig = (job, job.revision if job else 0, where, tuple(options.items()))
        if self.signature == sig:
            return
        self.signature = sig
        self.camera_points = []
        self.samples = None
        for h in self.parts:
            h.remove()
        self.parts = []
        self.drawn = self.visible = 0
        self.slice_cm = []
        if not job or job.state == "waiting":
            return
        grid = job.layout
        self.scale = None
        bit = BITS.get(options["layer"], BITS["B"])
        hit = (job.rows & bit) != 0
        codes = np.where(hit[0], 1, 0)
        both = (job.rows[0] & DONE) != 0
        if len(hit) == 2:
            both = ((job.rows & DONE) != 0).all(axis=0)
            codes[~both] = 0
            codes[both & hit[0] & ~hit[1]] = 2
            codes[both & ~hit[0] & hit[1]] = 3
        if options["miss"]:
            codes[(codes == 0) & both] = 4
        if options["layer"] == "C":
            codes[both & ((job.rows & UNKNOWN) != 0).any(axis=0)] = 5
        if grid.yaw:
            # Keep zero-count tiles selectable, including inconclusive paths.
            codes[:] = 0
            if grid.space == "xy" or options["miss"]:
                codes[both] = 4
            codes[job.available > 0] = 1
        if where:
            keep = np.zeros(grid.shape, bool)
            for i, j in where:
                keep.swapaxes(0, i)[j] = True
                self.slice_cm.append((i, grid.axes()[i][j]))
            codes[~keep.ravel()] = 0
        height = job.task.scene.height
        alpha = options["opacity"] / 100
        if options["envelope"] and grid.space == "xyz" and job.state == "complete":
            mesh = shell(codes == 1, grid, height)
            if mesh:
                self.parts.append(
                    self.api.add_mesh_simple(
                        "/samples/skin",
                        *mesh,
                        color=TEAL,
                        side="double",
                        opacity=min(0.18, alpha * 0.24),
                        cast_shadow=False,
                        receive_shadow=False,
                    )
                )
        ids = np.flatnonzero(codes)
        if not len(ids):
            return
        self.visible = len(ids)
        # Bound Viser's instance buffer independently of coverage, stats and export.
        if len(ids) > 40000:
            ids = ids[np.linspace(0, len(ids) - 1, 40000, dtype=int)]
        self.drawn = len(ids)
        points = grid.points(ids)
        colors = np.array([GRAY, TEAL, ORANGE, BLUE, GRAY, VIOLET], np.uint8)[codes[ids]]
        if grid.yaw:
            palette = np.array([GRAY, (87, 116, 214), (46, 200, 175), (251, 201, 90)])
            colors = np.stack([np.interp(job.available[ids], [0, 1, 12, 24], c)
                               for c in palette.T], axis=1).astype(np.uint8)
            if job.selected is not None:
                colors[ids == job.selected] = (253, 110, 170)
        if grid.analysis:
            col = job.metrics[:, "DEFGH".index(options["layer"])]
            vals = col[ids]
            valid = np.isfinite(vals)
            if valid.any():
                lo, hi = float(vals[valid].min()), float(vals[valid].max())
                self.scale = [lo, hi]
                t = (vals[valid] - lo) / (hi - lo) if hi > lo else np.full(valid.sum(), 0.5)
                palette = np.array([[117, 104, 245], [43, 175, 222], [55, 225, 169], [255, 204, 83]])
                colors[valid] = np.stack([np.interp(t, [0, 0.33, 0.67, 1], c) for c in palette.T], axis=1)
        if grid.space == "xy":
            geometry = trimesh.creation.box((grid.steps[0] * 0.009, grid.steps[1] * 0.009, 0.001))
        else:
            radius = min(options["radius"] * 0.001, min(grid.steps) * 0.0045)
            geometry = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        self.draw_id += 1
        obj = self.api.add_batched_meshes_simple(
            f"/samples/points{self.draw_id}",
            geometry.vertices,
            geometry.faces,
            np.tile([1.0, 0, 0, 0], (len(ids), 1)),
            points * 0.01 + [0, 0, height],
            batched_colors=colors,
            opacity=alpha,
            lod="off",
            cast_shadow=False,
            receive_shadow=False,
            material="toon3",
        )
        self.parts.append(obj)
        # Billboard counts are for ordinary XY grids. Never populate a dense
        # volume with thousands of DOM labels or redraw them on every batch.
        if (grid.yaw and grid.space == "xy" and options["numbers"]
                and job.state == "complete" and job.reached <= 300 and alpha > 0):
            for i in np.flatnonzero(job.available[ids]):
                self.parts.append(self.api.add_label(
                    f"/samples/number{self.draw_id}_{i}", str(job.available[ids[i]]),
                    position=points[i] * 0.01 + [0, 0, height + 0.002],
                    anchor="center-center", font_size_mode="scene",
                    font_scene_height=min(grid.steps[:2]) * 0.004, depth_test=True,
                ))

        self.camera_points = (points[codes[ids] == 1] * .01 + [0, 0, height]).tolist()
        if alpha > 0:
            self.samples = (
                job,
                points,
                points * 0.01 + [0, 0, height],
                np.array(grid.steps[:2]) * 0.0045 if grid.space == "xy" else radius,
                obj,
            )


def sample_hit(centers, radius, origin, direction, pixel_scale):
    """Keep XY tile boundaries exact. Give tiny 3D spheres an 8 px hit radius."""
    d = np.asarray(direction, float)
    delta = centers - origin
    if np.ndim(radius):
        if abs(d[2]) < 1e-8:
            return None
        t = delta[0, 2] / d[2]
        if t <= 0:
            return None
        hits = np.flatnonzero((np.abs(delta[:, :2] - d[:2] * t) <= radius).all(axis=1))
        return int(hits[0]) if len(hits) else None
    along = np.einsum("ij,j->i", delta, d)
    residual = delta - along[:, None] * d
    miss = np.linalg.norm(residual, axis=1)
    exact = np.flatnonzero((along > 0) & (miss <= radius))
    if len(exact):
        return int(exact[along[exact].argmin()])
    near = np.flatnonzero((along > 0) & (miss <= along * pixel_scale * 8))
    if len(near):
        return int(near[(miss[near] / along[near]).argmin()])
    return None
