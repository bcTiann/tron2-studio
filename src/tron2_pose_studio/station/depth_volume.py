"""Shared RGB-D history for the full-density profiles and Viser display.

Only display data goes through this module. Pixel picks keep their original
depth/pose and 3-D picks must be backed by a current sensor pixel.
"""
import ctypes as ct
from concurrent.futures import wait
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .camera_edit import support
from .cloud import Layer

log = logging.getLogger(__name__)
EYES = ("head", "left_wrist", "right_wrist")
BUCKETS = 1 << 19
MAX_CLOUD = 320_000
SAMPLE = np.dtype([("xyz", "3f4"), ("q", "f4"), ("rgb", "3u1"), ("flag", "u1"), ("pixel", "i4"), ("measured", "3f4")])
CLOUD = np.dtype([("xyz", "3f4"), ("measured", "3f4"), ("rgb", "3u1"), ("pad", "u1")])
assert SAMPLE.itemsize == 36 and CLOUD.itemsize == 28


@lru_cache(1)
def library():
    """Build once per process in a private directory, never load a stale binary."""
    try:
        with TemporaryDirectory(prefix="studio-volume-") as folder:
            target = Path(folder) / "volume.so"
            flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
            subprocess.run(["c++", "-std=c++17", "-O3", *flags, str(Path(__file__).with_suffix(".cpp")),
                            "-o", str(target)], check=True, timeout=30, capture_output=True)
            lib = ct.CDLL(str(target))
    except (OSError, subprocess.SubprocessError):
        log.exception("Depth volume unavailable, using single-frame display")
        return None
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    for name, args in {
        "render_body": [i,p,p,p,i,i,f,p],
        "project_depth": [i,i,p,p,p,p,p,p,p,i,i,f,p,p],
        "merge_depth": [p,i,p,i,i,i,i],
        "export_depth": [p,i,i,i,p,i,p,i,p,p,p,p],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = i if name == "project_depth" else None
    return lib


def f32(a):
    return np.ascontiguousarray(a, np.float32)


@dataclass
class Observation:
    samples: np.ndarray
    visibility: np.ndarray
    stamp: int


def robot_samples(mask):
    """Freeze current transforms before a worker consumes them. Use visual meshes."""
    if mask is None:
        return [], {}
    surfaces, jaws = [], {}
    m = mask.world.m
    for (g, _, tree, pad), (center, rotation, *_) in zip(mask.parts, mask.transforms, strict=True):
        if tree is None or m.geom_group[g] != 1:
            continue
        name = m.body(m.geom_bodyid[g]).name
        surfaces.append((g, center, rotation, tree.data, pad))
        if "_jaw_" in name:
            jaws[name] = (center, rotation)
    return surfaces, jaws


class Volume:
    def __init__(self):
        self.cells = np.zeros((4*BUCKETS, 32), np.uint8)
        self.cloud = np.empty(MAX_CLOUD, CLOUD)
        self.profiles = np.empty((len(self.cells), 7), np.int16)
        self.buffers = {}
        self.surfaces = {}
        self.silhouettes = {}
        self.latest = {}
        self.latest_frames = np.zeros(len(EYES), np.uint32)
        self.captures = {}
        self.show_body = None
        self.frame = 0
        self.last_serial = None
        self.origin = monotonic()

    def snapshot(self, mask):
        parts, jaws = robot_samples(mask)
        poses = []
        for g, center, rotation, vertices, pad in parts:
            if g not in self.surfaces:
                self.surfaces[g] = f32(vertices)
            poses.append((center, rotation, self.surfaces[g], pad))
        outlines = {}
        for name, (center, rotation) in jaws.items():
            if name not in self.silhouettes:
                m = mask.world.m
                geom = next(g for g, *_ in parts if m.body(m.geom_bodyid[g]).name == name)
                mesh = m.geom_dataid[geom]
                start = m.mesh_vertadr[mesh]
                self.silhouettes[name] = support(m.mesh_vert[start:start+m.mesh_vertnum[mesh]])
            outlines[name] = (self.silhouettes[name] @ rotation.T + center).round(5).tolist()
        return poses, outlines

    def observe(self, item):
        from .vision import pixel_rays

        name, view, parts, spec = item
        f = view.frame
        live = getattr(f, "sensor", None) is not None
        if live:
            meta = f.sensor.meta
            raw = f.sensor.raw
            depth = f.display if f.display is not None else raw
            matrix = np.array(meta["k"]).reshape(3, 3)
            rays = pixel_rays(depth.shape, tuple(matrix.ravel()), 1)
            ext = np.eye(4)
            ext[:3,:3] = np.array(meta["rot"]).reshape(3,3,order="F")
            ext[:3,3] = meta["trans"]
            pose = view.transform @ ext
            lens = f32([*ext[:3].ravel(), 1, f.matrix[0,0], f.matrix[1,1], f.matrix[0,2], f.matrix[1,2]])
            dist = np.zeros(5)
        else:
            depth = raw = f.depth
            pose, matrix, rays = view.transform, f.matrix, f.rays
            lens = np.zeros(17, np.float32)
            dist = np.asarray(spec.distortion).ravel()[:5]
        h,w = depth.shape
        rgb = np.ascontiguousarray(f.rgb, np.uint8)
        rh,rw = rgb.shape[:2]
        if (raw.shape != (h,w) or rays.shape != (h,w,3) or rgb.shape != (rh,rw,3)
                or pose.shape != (4,4) or h*w >= 1<<24 or len(dist)!=5):
            raise ValueError("Inconsistent RGB-D geometry")
        raw = np.ascontiguousarray(raw, np.uint16)
        depth = np.ascontiguousarray(depth, np.uint16)
        rays, pose = f32(rays), f32(pose)
        k = f32([*matrix.ravel(), *dist, int(not live)])
        if name not in self.buffers or len(self.buffers[name]) != h*w:
            self.buffers[name] = np.empty(h*w, SAMPLE)
        buf = self.buffers[name]
        model = np.zeros((h,w),np.float32)
        inv = pose[:3,:3].T
        lib = library()
        for center, rotation, vertices, pad in parts:
            transform = f32(np.column_stack((inv @ rotation, inv @ (center-pose[:3,3]))))
            lib.render_body(len(vertices),vertices.ctypes.data,transform.ctypes.data,k.ctypes.data,
                            w,h,pad*.45,model.ctypes.data)
        front = np.zeros((rh,rw),np.uint16)
        stamp = getattr(f,"depth_ns",f.timestamp_ns)
        skew = abs(stamp - f.timestamp_ns) / 1e9
        confidence = k[0] / 500 / (1 + 20*skew)
        n = lib.project_depth(w,h,depth.ctypes.data,raw.ctypes.data,rays.ctypes.data,pose.ctypes.data,
                              lens.ctypes.data,model.ctypes.data,rgb.ctypes.data,rw,rh,confidence,
                              buf.ctypes.data,front.ctypes.data)
        return Observation(buf[:n],front,stamp)

    def update(self, snapshots, target, stride, show_body, pool, serial):
        lib = library()
        if self.show_body != show_body:
            if self.show_body is not None:
                self.cells.fill(0)
                self.latest.clear()
                self.latest_frames.fill(0)
                self.captures.clear()
            self.show_body = show_body
        # Reframing a frozen packet is not a new camera observation.
        if self.last_serial != serial or not self.frame:
            self.frame += 1
            self.last_serial = serial
            self.frame_ms = int((monotonic()-self.origin)*1000)
        now = self.frame_ms
        observations, jobs = {}, []
        side, offset = target[5:7] if len(target) >= 7 else ("left", 42.)
        overhead = len(target) == 8 and target[7]
        target = target[:5]
        hand = None
        jaws = {}
        for name, view, mask, spec in snapshots:
            parts, outline = self.snapshot(mask)
            frames = getattr(mask, "hand_frames", {})
            if side in frames and (hand is None or name == side + "_wrist"):
                tcp, rotation = frames[side]
                point = tcp + rotation[:, 0] * (offset * .001)
                hand = dict(side=side, point=point.tolist(), rotation=rotation.tolist())
            if name=="head" or not jaws:
                jaws = outline
            stamp = getattr(view.frame, "depth_ns", view.frame.timestamp_ns)
            if name not in self.latest or self.latest[name].stamp != stamp:
                jobs.append((name,view,[] if show_body else parts,spec))
            else:
                observations[name] = self.latest[name]
        futures = [pool.submit(self.observe,item) for item in jobs]
        for item, future in zip(jobs, futures, strict=True):
            obs = future.result()
            name = item[0]
            observations[name] = self.latest[name] = obs
            eye = EYES.index(name)
            self.latest_frames[eye] = self.frame
            # Per-source nanoseconds stay exact in JS. Each packed sample
            # indexes the capture table by the low 16 bits of its frame.
            stamps = self.captures.setdefault(self.frame & 0xffff, (now, [None]*len(EYES)))[1]
            stamps[eye] = str(obs.stamp)
            lib.merge_depth(self.cells.ctypes.data,BUCKETS-1,obs.samples.ctypes.data,len(obs.samples),
                            eye,now,self.frame)
        return self.export(observations, target, stride, jaws, now, serial, pool, hand, overhead)

    def export(self, observations, target, stride, jaws, now, serial, pool, hand=None, overhead=False):
        density = {0:0, 1:1, 2:3, 3:6, 5:15, 9:40}[stride]
        counts = np.zeros((4,2),np.int32)
        target = f32(target)
        if target.shape != (5,):
            raise ValueError("Invalid cut plane")
        target = f32([*target, *(hand["point"] if hand else target[:3]), overhead])
        current = (ct.c_void_p * 3)(*(observations[name].samples.ctypes.data if name in observations else None
                                      for name in EYES))
        # Partition the read-only scan by hash bucket. Each task owns disjoint
        # output buffers and the futures are joined before the next merge.
        def scan(i):
            length = len(self.cells)//4
            cells = self.cells[i*length:(i+1)*length]
            cloud = self.cloud[i*(MAX_CLOUD//4):(i+1)*(MAX_CLOUD//4)]
            profile = self.profiles[i*length:(i+1)*length]
            library().export_depth(cells.ctypes.data,len(cells),now,self.frame,target.ctypes.data,
                                   density,cloud.ctypes.data,len(cloud),profile.ctypes.data,counts[i].ctypes.data,
                                   current,self.latest_frames.ctypes.data)
            n,m = counts[i]
            return cloud[:m], profile[:n]

        jobs = [pool.submit(scan,i) for i in range(4)]
        wait(jobs)
        clouds, profiles = zip(*(job.result() for job in jobs),strict=True)
        n = sum(map(len,profiles))
        result = {}
        if any(map(len,clouds)):
            # Copy strided fields once, without concatenating intermediate records.
            def stack(field):
                return np.concatenate([c[field] for c in clouds])
            result["fused"] = Layer(stack("xyz"),stack("rgb"),stack("measured"),.0016*np.sqrt(density))
        self.captures = {k:v for k,v in self.captures.items() if now-v[0]<2000}
        meta = dict(serial=serial, count=int(n), jaws=jaws, hand=hand, words=self.profiles.shape[1],
                    eyes=EYES, captureNs={k:v[1] for k,v in self.captures.items()},
                    depth={k:list(v.visibility.shape) for k,v in observations.items()})
        header = json.dumps(meta,separators=(",",":")).encode()
        header += b" "*(-len(header)%4)
        packet = b"".join([struct.pack("<I",len(header)),header,*(memoryview(p) for p in profiles),
                           *(memoryview(v.visibility) for v in observations.values())])
        return result, packet
