"""Remote workspace IK only. Planning and motion stay in the local process."""

import atexit
import json
import logging
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import CancelledError

import numpy as np

from ..reach.batch import key, settings
from ..reach.limits import CURRENT

log = logging.getLogger(__name__)


def enabled(task):
    return bool(os.getenv("TRON2_CUROBO_HOST")) and task.limits == CURRENT


def endpoint_id(task):
    return ("curobo-lm-v1-deep:" if os.getenv("TRON2_CUROBO_DEEP") == "1" else "curobo-lm-v1:") + key(task)


class Channel:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.retry_at = 0.0

    def close(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()

    def request(self, req, cancel):
        packet = json.dumps(req, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        with self.lock:
            if cancel.is_set():
                raise CancelledError
            if time.monotonic() < self.retry_at:
                raise ConnectionError("GPU reconnect pending")
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self.close()
                    path = os.environ["TRON2_CUROBO_DIR"]
                    self.proc = subprocess.Popen(
                        [
                            "ssh",
                            "-T",
                            "-oBatchMode=yes",
                            "-oConnectTimeout=4",
                            "-oServerAliveInterval=4",
                            "-oServerAliveCountMax=2",
                            os.environ["TRON2_CUROBO_HOST"],
                            "cd " + shlex.quote(path) + " && exec python3 -u relay.py",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                    )
                proc = self.proc
                # A bounded wait also covers a remote interpreter hung inside CUDA.
                timeout = threading.Timer(28, proc.kill)
                timeout.daemon = True
                timeout.start()
                try:
                    proc.stdin.write(packet)
                    proc.stdin.flush()
                    line = proc.stdout.readline(4096)
                    if not line:
                        raise EOFError("GPU worker disconnected")
                    meta = json.loads(line)
                    if meta.get("version") != 1:
                        raise ValueError(meta.get("error", "GPU protocol version"))
                    size = meta["bytes"]
                    if not 0 <= size <= len(req["index"]) * (3 + 256 * 28):
                        raise ValueError("GPU response size")
                    body = proc.stdout.read(size)
                    if len(body) != size:
                        raise EOFError("Truncated GPU response")
                finally:
                    timeout.cancel()
                return meta, body
            except Exception:
                self.close()
                self.retry_at = time.monotonic() + 5
                raise


channel = Channel()
atexit.register(channel.close)


def request_data(e, layout, ids, all_solutions):
    task = e.task
    scene = task.scene
    w = e.world
    hashes = settings(task)["scene"]
    low = list(layout.low)
    if layout.space == "xy":
        low[2] = layout.height
    return {
        "version": 1,
        "arm": task.side[0].upper(),
        "xml": hashes["xml_sha256"],
        "urdf": hashes["urdf_sha256"],
        "shape": layout.shape,
        "index": ids.tolist(),
        "steps": layout.steps,
        "low": low,
        "goal": task.goal.ravel().tolist(),
        "shift": task.shift.tolist(),
        "power": task.power,
        "bounds": task.bounds.tolist(),
        "wrist": task.wrist,
        "origin": e.origin.tolist(),
        "delta": e.delta.tolist(),
        "radius": float(e.radius),
        "qpos": w.d.qpos.tolist(),
        "ids": w.ids.tolist(),
        "tip": w.tip.tolist(),
        "objects": hashes["obstacles"],
        "scene": [scene.cameras, scene.table_center, scene.table_size, scene.height],
        "contact": [
            scene.table_enabled,
            scene.table_yaw,
            task.jaw_overlap_m if scene.table_enabled else 0.0,
            [(a, b) for a, b, _ in task.stationary_contacts],
        ],
        "deep": os.getenv("TRON2_CUROBO_DEEP") == "1",
        "all": all_solutions,
    }


def scan_chunk(e, layout, ids, cancel, all_solutions=False):
    req = request_data(e, layout, ids, all_solutions)
    meta, body = channel.request(req, cancel)
    if cancel.is_set():
        raise CancelledError
    n = len(ids)
    a = np.frombuffer(body, dtype=np.uint8, count=n)
    counts = np.frombuffer(body, dtype="<u2", offset=n, count=n)
    q = np.frombuffer(body, dtype="<f4", offset=3 * n).reshape(-1, 7).astype(float)
    if (
        not np.isin(a, [0, 1]).all()
        or np.any((counts > 0) & (a == 0))
        or int(counts.sum()) != meta["solutions"]
        or not e.world.within(q).all()
    ):
        raise ValueError("Invalid cuRobo scan result")
    sizes = counts if all_solutions else counts > 0
    if int(sizes.sum()) != len(q):
        raise ValueError("Missing cuRobo witnesses")
    log.info("cuRobo %s %d points, %d valid endpoints, %d solutions", e.task.side, n, meta["final"], len(q))
    start = 0
    result = {}
    for i, has_ik, size in zip(ids, a, sizes):
        end = start + int(size)
        result[int(i)] = {
            "A": bool(has_ik),
            "B": bool(size),
            "C": False,
            "paths": [],
            "solutions": q[start:end].tolist(),
            "status": "preview" if size else "endpoint_collision" if has_ik else "no_ik",
        }
        start = end
    return result
