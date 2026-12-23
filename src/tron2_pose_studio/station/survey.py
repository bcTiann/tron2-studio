"""Debounce changes in scan inputs separately from target and display edits."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import monotonic

import numpy as np

from .comparison import Reference
from .mapview import MapView
from .yaw_scan import YawScan
from .metrics import METRICS
from .scan import BITS, REGIONS, Layout, Scan

DELAY = 0.30


class Survey:
    def __init__(self, server, post, folder):
        self.server = server
        self.post = post
        self.folder = folder
        self.view = MapView(server.scene, post)
        self.grid = Layout()
        self.reference = None
        self.spacing = {"xyz": (10.0, 10.0, 10.0), "xy": (5.0, 5.0, 10.0)}
        self.locks = {"xyz": True, "xy": True, "point": True}
        self.options = {
            "layer": "B",
            "yawMode": "path",
            "numbers": True,
            "radius": 11,
            "opacity": 78,
            "slices": (),
            "envelope": False,
            "miss": False,
        }
        self.show_box = False
        self.editing = None
        self.job = None
        self.future = None
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="survey")
        self.deadline = None
        self.serial = 0
        self.center = None
        self.teach = False

    def close(self):
        self.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def stop(self):
        self.deadline = None
        if self.job:
            self.job.cancel.set()
            self.job.state = "cancelled"
        if self.future:
            self.future.cancel()
            self.future = None

    def sync(self, task, cm, teach, user_pyr=None):
        self.center = cm
        self.teach = teach
        if teach or self.grid.space == "point":
            self.editing = None
            if self.job:
                self.stop()
                self.job = None
            return
        # XYZ translation is a selection. An XY plane depends only on grasp height.
        layout = replace(self.grid, height=round(float(cm[2]), 8) if self.grid.space == "xy" else None)
        pyr = task.pyr
        if layout.yaw:
            # At vertical pitch, decomposing the matrix merges roll into yaw.
            p, _, r = task.pyr if user_pyr is None else user_pyr
            pyr = (p, 0, r)
        task = replace(task, pyr=tuple(round(float(x), 9) for x in pyr))
        ref = self.reference if layout.comparison else None
        if self.job and (self.job.task, self.job.layout, self.job.reference) == (task, layout, ref):
            return
        self.stop()
        self.serial += 1
        scan_type = YawScan if layout.yaw else Scan
        self.job = scan_type(self.folder, task, layout, cm, self.options["slices"], ref)
        if layout.yaw:
            self.job.filter(self.options["yawMode"])
        self.deadline = monotonic() + DELAY

    def tick(self, dragging):
        if self.deadline is None or monotonic() < self.deadline or dragging or self.editing is not None:
            return False
        self.deadline = None
        self.job.state = "running"
        self.job.center = self.center
        self.job.slices = self.options["slices"]
        self.future = self.executor.submit(self.job.run, lambda *args: self.post("progress", args))
        return True

    def progress(self, job, *args):
        if job is self.job and not job.cancel.is_set():
            job.update(*args)

    def edit_corner(self, i, phase, point, task):
        if not self.show_box or self.teach:
            return
        self.editing = i if phase != "end" else None
        if self.editing is None:
            self.view.box_key = None
        p = np.clip(np.round((np.array(point) - [0, 0, task.scene.height]) * 100, 1), -999, 999)
        if i == 0:
            self.grid = replace(self.grid, low=tuple(np.minimum(p, np.array(self.grid.high) - 0.1).tolist()))
        else:
            self.grid = replace(self.grid, high=tuple(np.maximum(p, np.array(self.grid.low) + 0.1).tolist()))

    def action(self, command, value, uid):
        g = self.grid
        if command == "yaw":
            space = "xy" if g.space == "point" else g.space
            self.grid = replace(g, space=space, steps=self.spacing[space], yaw=not g.yaw,
                                analysis=False, comparison=False, paths=not g.yaw)
            self.options["layer"] = "C" if self.grid.yaw else "B"
        elif command == "yawMode" and g.yaw and value in ("end", "direct", "path"):
            self.options["yawMode"] = value
            if self.job:
                self.job.filter(value)
        elif g.yaw and command in ("compare", "reference", "layer", "paths", "detour"):
            return
        elif command == "space" and value in ("point", "xy", "xyz"):
            if value == "point" and g.yaw:
                g = replace(g, yaw=False, paths=False)
                self.options["layer"] = "B"
            self.grid = replace(g, space=value, steps=self.spacing.get(value, g.steps))
            if value != "xyz":
                self.show_box = False
                self.editing = None
        elif command == "step":
            i, v = value
            if type(i) is not int or not 0 <= i < 3 or type(v) not in (float, int) or not 0.1 <= v <= 1000:
                raise ValueError
            steps = list(g.steps)
            for j in range(3 if g.space == "xyz" else 2):
                if j == i or self.locks[g.space]:
                    steps[j] = round(float(v), 4)
            self.grid = replace(g, steps=tuple(steps))
            self.spacing[g.space] = tuple(steps)
        elif command == "lock":
            if not self.locks[g.space]:
                self.locks[g.space] = True
                try:
                    self.action("step", [0, g.steps[0]], uid)
                except (ValueError, OverflowError):
                    self.locks[g.space] = False
                    raise
            else:
                self.locks[g.space] = False
        elif command == "region" and isinstance(value, str):
            if value not in REGIONS:
                raise ValueError("Unknown region")
            low, high = REGIONS[value]
            self.grid = replace(g, low=low, high=high)
            self.editing = None
        elif command == "region":
            low, high = value
            if any(not isinstance(p, list) or len(p) != 3 for p in (low, high)):
                raise ValueError
            self.grid = replace(g, low=tuple(low), high=tuple(high))
        elif command == "box":
            self.show_box = not self.show_box
            self.editing = None
        elif command == "layer" and value in (*BITS, *METRICS):
            self.options["layer"] = value
            if value in METRICS:
                self.grid = replace(g, paths=False, comparison=False, analysis=True)
            else:
                self.grid = replace(g, paths=value == "C" or g.paths, analysis=False)
        elif command == "paths" and not g.analysis:
            self.grid = replace(g, paths=not g.paths)
            if g.paths and self.options["layer"] == "C":
                self.options["layer"] = "B"
        elif command == "reference" and not g.analysis and self.job:
            if value == "reset":
                self.reference = None
            elif value == "capture":
                self.reference = Reference.capture(self.job.task)
            else:
                base = Reference.capture(self.job.tasks[-1])
                self.reference = base.edit(value)
            self.grid = replace(g, comparison=True)
        elif command == "compare" and not g.analysis:
            self.grid = replace(g, comparison=not g.comparison)
        elif command in ("radius", "opacity"):
            if type(value) not in (int, float) or not 1 <= value <= (100 if command == "opacity" else 50):
                raise ValueError
            self.options[command] = value
        elif command == "slice" and type(value) is int and value in (0, 1, 2):
            self.options["slices"] = tuple(sorted(set(self.options["slices"]) ^ {value}))
        elif command in ("miss", "envelope", "numbers"):
            self.options[command] = not self.options[command]
        elif command == "control" and self.job:
            if value == "pause":
                self.job.pause.set()
            elif value == "resume":
                if self.job.state in ("cancelled", "failed", "complete"):
                    self.stop()
                    self.job = None
                else:
                    self.job.pause.clear()
                    self.job.state = "running"
            elif value == "cancel":
                self.stop()
        elif command == "export" and value in ("json", "md") and self.job:
            for client in self.server.get_clients().values():
                if str(client.client_id) == uid:
                    client.send_file_download(
                        "TRON2-" + g.space + "." + value, self.job.export(value), save_immediately=True
                    )

    def state(self, task):
        j = self.job
        g = self.grid
        self.view.bounds(
            (g.low, g.high) if self.show_box and not self.teach else None, task.scene.height, self.editing
        )
        self.view.paint(j, self.center, self.options)
        return dict(
            scale=self.view.scale,
            yaw=g.yaw,
            yawInfo=j.detail() if j and j.layout.yaw else None,
            space=g.space,
            steps=g.steps,
            region=next((k for k, bounds in REGIONS.items() if (g.low, g.high) == bounds), "custom"),
            low=g.low,
            high=g.high,
            box=self.show_box,
            lock=self.locks[g.space],
            total=g.total,
            state=(
                "paused"
                if j.pause.is_set() and not j.cancel.is_set() and j.state in ("running", "waiting", "paused")
                else j.state
            )
            if j
            else "off",
            stats=j.stats if j else [],
            profiles=[t.limits.name for t in j.tasks] if j else [],
            hits=j.hits if j else 0,
            backend=j.backend if j else "local",
            elapsed=j.elapsed if j else 0,
            serial=self.serial,
            compare=g.comparison,
            frozen=self.reference is not None,
            conditions=[Reference.capture(t).label() for t in j.tasks] if j else [],
            difference=j.delta(self.options["layer"]) if j else None,
            paths=g.paths,
            sliceCm=self.view.slice_cm,
            drawn=self.view.drawn,
            visible=self.view.visible,
            **self.options,
        )
