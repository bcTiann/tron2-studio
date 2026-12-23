"""One-arm LimX 2.8.7 pose planning. The SSH peer has no robot transport."""
import logging
import os
import select
import shlex
import subprocess
import threading
from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.interpolate import make_interp_spline

from ..reach.planning import candidate, empty_result
from ..reach.world import SLICES, quat
from .timing import Trajectory


@dataclass(frozen=True)
class LimXRoute(Trajectory):
    tcp: tuple = ()
    method: str = "MoveP"

    @property
    def mode(self):
        return self.method


# The two native planners use different error enums.
ERRORS = {
    "MoveP": {4: "movep_start", 7: "no_ik", 8: "movep_limit", 9: "bound",
              11: "movep_iterations", 12: "movep_time"},
    "MoveL": {4: "movep_start", 5: "movel_wrist", 6: "movep_start", 9: "no_ik",
              10: "movep_limit", 11: "bound", 12: "movel_position",
              13: "movel_wrist", 14: "movel_tracking"},
}


class Planner:
    """Keep a warm 2.8.7 planner for one native method. Retire a cancelled query with its pipe."""
    def __init__(self, host, root):
        script = root.rstrip("/") + "/env/robot_manager/tron2_arm/movep.sh"
        self.cmd = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8", host,
                    "exec bash " + shlex.quote(script)]
        self.lock = threading.Lock()
        self.proc = None
        self.cache = OrderedDict()

    def close(self):
        p, self.proc = self.proc, None
        if p:
            p.terminate()
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
            p.stdin.close()

    def request(self, payload, cancel):
        # Only cache native replies to identical inputs. Keep transport failures retryable.
        key = tuple(payload)
        with self.lock:
            if cancel.is_set():
                raise CancelledError
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            reply = self._exchange(payload, cancel)
            if not cancel.is_set():
                self.cache[key] = reply
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
            return reply

    def _exchange(self, payload, cancel):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p = self.proc
        try:
            p.stdin.write((" ".join(map(str, payload)) + "\n").encode())
            p.stdin.flush()
            buf = bytearray()
            deadline = monotonic() + 60
            size = None
            while size is None or len(buf) < size:
                if cancel.is_set():
                    raise CancelledError
                if monotonic() > deadline:
                    raise TimeoutError("LimX planner timeout")
                if not select.select([p.stdout], [], [], .05)[0]:
                    continue
                packet = os.read(p.stdout.fileno(), 65536)
                if not packet:
                    raise ConnectionError("LimX planner disconnected")
                buf.extend(packet)
                while size is None and b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    if not line.startswith(b"MOVE "):
                        continue  # namespace launcher banner
                    code, count = map(int, line.split()[1:3])
                    if code:
                        return code, None
                    if not 6 <= count <= 30001:
                        raise ValueError("Invalid LimX samples")
                    size = count * 14 * 8
            return 0, np.frombuffer(buf, "<f8").reshape(-1, 14)
        except Exception:
            self.close()
            raise

    def solve(self, task, cm, percent, cancel, method="MoveP"):
        result = dict(empty_result(), source=method, scores=[], status="movep_offline")
        xyz = task.target(cm)
        tcp = tuple(map(float, [*(xyz - task.shift), *quat(task.goal)]))
        q = task.scene.start[:14]
        # 1 s at 100%, 2 s at Tron2 GUI's default 50%. Quantize to complete 300 Hz ticks.
        seconds = np.ceil(30000 / percent) / 300
        try:
            group = {"MoveP": 0, "MoveL": 2}[method] + int(task.side == "right")
            code, rows = self.request([group, seconds, *q, *tcp], cancel)
        except (OSError, ValueError, subprocess.SubprocessError):
            logging.exception("LimX %s unavailable", method)
            return result
        if code:
            status = "movep_same" if code == -1 else ERRORS[method].get(code, "movep_rejected")
            return dict(result, status=status, code=code)
        axes = SLICES[task.side]
        other = SLICES["right" if task.side == "left" else "left"]
        path = rows[:, axes].copy()
        result["status"] = "review_failed"
        if (not np.isfinite(rows).all() or not np.allclose(rows[0], q, rtol=0, atol=1e-8)
                or not np.allclose(rows[:, other], q[other], rtol=0, atol=1e-8)):
            return result
        # Preserve the actual samples. Interpolate only for the playback cursor and chart.
        duration = (len(path) - 1) / 300
        base = duration * percent / 100
        spline = make_interp_spline(np.linspace(0., 1., len(path)), path, k=5)
        route = LimXRoute(path[[0, -1]], np.array([0., base]), np.array([0.]),
                           np.array([[[0.], [1/base], [0.], [0.]]]), spline, percent, tcp, method)
        end = [path[-1].tolist()]
        # B and C are Tron2 GUI collision-test classifications, not native approvals.
        return dict(result, status="ok", A=True, B=None, C=None, free=end, solutions=end,
                    paths=[candidate(route.vertices, method)], trace=path, route=route)
