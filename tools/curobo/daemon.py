"""Persistent cuRobo worker. Only a private local Unix socket is exposed."""

import json
import os
import socketserver
import time
import traceback
from pathlib import Path

import mujoco as mj
from engine import Scan, np, torch


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(20)
        raw = self.rfile.readline(4000000)
        try:
            req = json.loads(raw)
            assert req["version"] == 1 and 0 < len(req["index"]) <= 4096
            scan = arms[req["arm"]]
            scan.deep = req["deep"]
            stamp = time.perf_counter()
            a, n, q, meta = scan.grid(req)
            assert len(a) == len(req["index"]) and np.all(a[n > 0])
            # Full solutions only for Mac C-path planning. Send one witness for B.
            if not req["all"]:
                q = q[(np.cumsum(n) - n)[n > 0]]
            payload = a.tobytes() + n.tobytes() + q.tobytes()
            meta.update(bytes=len(payload), version=1)
            print(
                "scan",
                scan.letter,
                len(n),
                meta["attempts"],
                int(a.sum()),
                meta["final"],
                len(q),
                round((time.perf_counter() - stamp) * 1000),
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - isolate each client request
            traceback.print_exc()
            meta = {"error": str(error)}
            payload = b""
        self.wfile.write(json.dumps(meta).encode() + b"\n" + payload)


if __name__ == "__main__":
    os.umask(0o077)
    assert mj.__version__ == "3.5.0"
    arms = {}
    for side in "LR":
        arms[side] = Scan(side)
        arms[side].warm()
        print("ready", side, torch.cuda.memory_reserved(), flush=True)
    Path("studio.sock").unlink(missing_ok=True)
    with socketserver.UnixStreamServer("studio.sock", Handler) as server:
        server.serve_forever()
