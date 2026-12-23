"""One SSH session per Tron2 GUI process. No network listener."""

import json
import socket
import sys

for request in sys.stdin.buffer:
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(25)
        conn.connect("studio.sock")
        conn.sendall(request)
        with conn.makefile("rb") as stream:
            header = stream.readline()
            size = json.loads(header).get("bytes", 0)
            data = stream.read(size)
            if len(data) != size:
                raise EOFError("Truncated GPU response")
            sys.stdout.buffer.write(header + data)
            sys.stdout.buffer.flush()
