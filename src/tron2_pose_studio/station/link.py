"""One explicit session per operator. No transport is opened by starting Tron2 GUI."""

from dataclasses import dataclass, replace
import logging
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np
from websocket import WebSocketException

from ..client import Tron2OfficialClient, joint_values
from ..presets import Pose
from ..reach.feedback import sample_pair
from ..reach.limits import CURRENT
from ..reach.world import SLICES, Task, World

HOLD = 1.5
AGE = 0.55
TOL = 0.005
SLOW_RAD_S = 0.02
JOINT = "request_get_joint_state"
CLAW = "request_get_limx_2fclaw_state"


MIN_VERSION = (2, 8, 7)


def supported(version):
    return version is not None and version >= MIN_VERSION


class Monitor(Tron2OfficialClient):
    def _send_request(self, title, data, guid):
        if title not in (JOINT, CLAW) or data not in (None, {}):
            raise RuntimeError("Read only")
        super()._send_request(title, data, guid)


class AuxiliaryClient(Monitor):
    """The combined station delegates only explicit head and claw events to this socket."""

    def _send_request(self, title, data, guid):
        if title in ("request_moveh", "request_set_limx_2fclaw_cmd"):
            return Tron2OfficialClient._send_request(self, title, data, guid)
        return super()._send_request(title, data, guid)


class Rehearsal:
    """In-memory controller with the same frame boundary. No network imports or I/O required."""

    def __init__(self, pose):
        self.pose = pose
        self.accid = "demo"
        self.controller_version = (2, 8, 7)
        self.motion = None

    def connect(self):
        pass

    def close(self):
        pass

    def wait_controller_version(self):
        return self.controller_version

    def request(self, key, _):
        t = monotonic()
        q = self.pose.q
        if self.motion:
            then, duration, end = self.motion
            u = min(1, (t - then) / duration)
            q = tuple(q + (end - np.array(q)) * u * u * (3 - 2 * u))
            if u == 1:
                self.pose = Pose(q, self.pose.claws)
                self.motion = None
        if key == JOINT:
            fields = {"names": [], "q": list(map(float, q))}
        elif key == CLAW:
            fields = {"left_opening": float(self.pose.claws[0]), "right_opening": float(self.pose.claws[1])}
        else:
            raise ValueError
        return {"accid": self.accid, "data": dict(result="success", timestamp=t, **fields)}

    def move_j(self, arm_q14, duration_sec):
        self.motion = (monotonic(), duration_sec, np.array([*arm_q14, *self.pose.q[14:]]))
        return {"result": "success"}


@dataclass(frozen=True)
class Frame:
    pose: Pose
    stamps: tuple
    when: float
    version: tuple
    identified: bool
    slow: bool
    joint_received: float = 0.0
    received: float = 0.0
    velocity_reported: bool = False
    axes_named: bool = False
    dq_rad_s: tuple | None = None

    @property
    def verified(self):
        return self.identified and supported(self.version)

    def fresh(self):
        return monotonic() - self.when < AGE and abs(self.stamps[0] - self.stamps[1]) <= AGE

    def still(self, prior):
        return (
            prior is not None
            and self.identified
            and prior.identified
            and self.slow
            and prior.slow
            and self.fresh()
            and prior.fresh()
            and self.version == prior.version
            and near(self.pose, prior.pose)
            and all(b > a for a, b in zip(prior.stamps, self.stamps, strict=True))
        )


def near(a, b):
    return np.max(abs(np.subtract(a.q, b.q))) <= TOL and a.claws == b.claws


def frame(client):
    when = monotonic()
    joint = client.request(JOINT, {})
    joint_received = monotonic()
    responses = [joint, client.request(CLAW, {})]
    received = monotonic()
    named = all(r.get("accid") == client.accid for r in responses)
    if any(r.get("accid") not in ("", None, client.accid) for r in responses):
        raise ValueError("Identity mismatch")
    j, c = [r["data"] for r in responses]
    stamps = (j["timestamp"], c["timestamp"])
    if not all(type(x) in (float, int) and isfinite(x) for x in stamps):
        raise ValueError("Invalid clock")
    # The 2.8.7 state protocol reports milliseconds. Frame compares seconds.
    # Scope this conversion to the verified read-only transport.
    if isinstance(client, Monitor) and supported(client.controller_version):
        stamps = tuple(x / 1000.0 for x in stamps)
    dq = j.get("dq")
    velocity = None
    if dq is not None:
        try:
            # Apply the same axis ordering and finite-value validation as for q.
            velocity = tuple(joint_values({"q": dq, "names": j.get("names", [])}).tolist())
        except (RuntimeError, OverflowError):
            velocity = None
    slow = dq is None or (velocity is not None and max(map(abs, velocity)) < SLOW_RAD_S)
    return Frame(
        sample_pair(j, c),
        stamps,
        when,
        client.controller_version,
        named,
        slow,
        joint_received,
        received,
        dq is not None,
        bool(j.get("names")),
        velocity,
    )


@dataclass(frozen=True)
class Direct:
    task: Task
    goal: tuple
    cm: tuple
    seconds: float

    def prepare(self, a, b):
        if not b.still(a) or not all(f.verified for f in (a, b)):
            raise ValueError("Not stationary or unrecognized")
        scene = self.task.scene
        if self.task.limits != CURRENT or not near(b.pose, Pose(scene.start, scene.openings)):
            raise ValueError("Start changed")
        real = replace(scene, start=b.pose.q, openings=b.pose.claws)
        task = replace(self.task, scene=real)
        w = World(task)
        end = list(real.start)
        end[SLICES[task.side]] = self.goal
        if not (w.endpoint(self.goal, task.target(self.cm)) and w.check([task.start, self.goal], 0.005)):
            raise ValueError("Recheck failed")
        return Pose(tuple(end), real.openings)


class Link:
    def __init__(self, args, post, present):
        self.args = args
        self.post = post
        self.present = present
        self.demo = args.offline
        self.capable = self.demo or args.enable_motion
        self.owner = None
        self.epoch = 0
        self.stop = Event()
        self.thread = None
        self.latest = None
        self.stable = False
        self.control = False
        self.busy = False
        self.hold = None
        self.command = None
        self.web_job = None
        self.message = "idle"
        self.axes_lock = Lock()
        self.axes = {}

    def queue_axes(self, serial, changes):
        with self.axes_lock:
            self.axes.update(changes)
            self.axes_serial = serial

    def flush_axes(self, client, epoch, pose):
        with self.axes_lock:
            if not self.axes or self.stop.is_set() or epoch != self.epoch:
                return
            axes, self.axes = self.axes, {}
            serial = self.axes_serial
        error = ""
        try:
            if "0" in axes or "1" in axes:
                head = np.asarray(pose.q[14:]).copy()
                for i in range(2):
                    if str(i) in axes:
                        head[i] = np.deg2rad(axes[str(i)])
                head = np.clip(head, [-0.785, -1.57], [1.047, 1.57])
                duration = max(0.15, float(np.max(abs(head - pose.q[14:])) / 0.8))
                client.move_h(head, duration)
            commands = {}
            for key, side in (("2", "left"), ("3", "right")):
                if key in axes:
                    v = axes[key]
                    commands[side] = v if isinstance(v, tuple) else (round(v), 50, 50)
            if commands:
                client.command_grippers(commands)
        except (RuntimeError, ValueError) as exc:
            error = str(exc)[:150]
        self.post("_axes", (epoch, serial, error))

    def connect(self, uid, scene):
        if self.owner is not None or (self.thread and self.thread.is_alive()):
            raise ValueError
        self.owner = uid
        self.epoch += 1
        self.stop = Event()
        self.message = "connecting"
        self.thread = Thread(target=self.run, args=(self.epoch, self.stop, scene), daemon=True)
        self.thread.start()

    def close(self, reason="idle"):
        self.stop.set()
        with self.axes_lock:
            self.axes.clear()
        if self.web_job:
            self.web_job.cancel.set()
        self.web_job = None
        self.epoch += 1
        self.owner = self.hold = self.latest = self.command = None
        self.message = reason
        self.control = self.stable = self.busy = False

    def run(self, epoch, stop, scene):
        client = None
        try:
            if self.demo:
                client = Rehearsal(Pose(scene.start, scene.openings))
            else:
                cls = Tron2OfficialClient if self.capable else Monitor
                if getattr(self.args, "studio_sources", False) and self.args.enable_motion:
                    cls = AuxiliaryClient
                client = cls(self.args.robot_host, self.args.robot_port, self.args.robot_id, timeout_sec=2.0)
            client.connect()
            client.wait_controller_version()
            previous = None
            last_update = [monotonic(), monotonic()]
            waiting = None
            while not stop.is_set():
                job = self.web_job
                if job and epoch == self.epoch and self.args.enable_motion and not self.capable:
                    # A single transport owns the robot. No concurrent gripper queries.
                    client.close()
                    if stop.is_set():
                        return
                    if not self.present(self.owner):
                        raise RuntimeError("Viewer disconnected")
                    job.execute(self.args)
                    if stop.is_set():
                        return
                    self.web_job = None
                    self.post("pathFinished", (epoch, job))
                    client = cls(
                        self.args.robot_host, self.args.robot_port, self.args.robot_id, timeout_sec=2.0
                    )
                    client.connect()
                    client.wait_controller_version()
                    previous = None
                    last_update = [monotonic(), monotonic()]
                current = frame(client)
                if previous and any(b < a for a, b in zip(previous.stamps, current.stamps, strict=True)):
                    raise ValueError("Clock rollback")
                for i in range(2):
                    if not previous or current.stamps[i] > previous.stamps[i]:
                        last_update[i] = current.received
                if current.received - min(last_update) > 1.0:
                    raise TimeoutError
                still = current.still(previous)
                self.post("feedback", (epoch, current, still))
                previous = current
                if not self.capable:
                    # Tron2 GUI monitoring has no transition into the legacy motion branch.
                    if isinstance(client, AuxiliaryClient) and current.verified:
                        self.flush_axes(client, epoch, current.pose)
                    stop.wait(0.02 if getattr(self.args, "studio_sources", False) else 0.1)
                    continue
                cmd = self.command
                if waiting:
                    expected, deadline = waiting
                    if still and current.verified and near(expected, current.pose):
                        waiting = None
                        self.post("completed", (epoch, "arrived", current))
                    elif monotonic() > deadline:
                        raise TimeoutError
                elif cmd and epoch == self.epoch:
                    self.command = None
                    if stop.wait(0.11):
                        break
                    first = frame(client)
                    if monotonic() - self.committed > AGE or not first.still(current):
                        self.post("completed", (epoch, "changed", first))
                        continue
                    if stop.wait(0.16):
                        break
                    last = frame(client)
                    try:
                        expected = cmd.prepare(first, last)
                    except ValueError:
                        self.post("completed", (epoch, "changed", last))
                    else:
                        if (
                            stop.is_set()
                            or not self.control
                            or not self.present(self.owner)
                            or epoch != self.epoch
                            or not last.fresh()
                            or not supported(client.controller_version)
                        ):
                            raise RuntimeError
                        response = client.move_j(list(expected.q[:14]), cmd.seconds)
                        if response.get("result") != "success" or response.get("success") is False:
                            raise RuntimeError
                        waiting = (expected, monotonic() + cmd.seconds + 3.0)
                stop.wait(0.1)
        except (
            RuntimeError,
            AttributeError,
            IndexError,
            OverflowError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            WebSocketException,
        ):
            if not stop.is_set():
                logging.getLogger(__name__).exception("Tron2 GUI feedback stopped")
                self.post("fault", epoch)
        finally:
            if client:
                client.close()

    def accept(self, epoch, current, still):
        if epoch != self.epoch:
            return False
        self.latest = current
        self.stable = still and current.fresh()
        if not self.stable or not current.verified:
            self.hold = None
            if not self.busy:
                self.control = False
        if self.message == "connecting":
            self.message = "linked"
        return True

    def gate(self, direct):
        if self.busy:
            return "sending"
        if not self.owner:
            return self.message
        f = self.latest
        if not f:
            return "connecting"
        if not self.stable or not f.fresh():
            return "unstable"
        if not self.capable:
            return "readonly" if f.verified else "version"
        if not f.verified:
            return "version"
        if direct is None:
            return "direct"
        if not near(f.pose, Pose(direct.task.scene.start, direct.task.scene.openings)):
            return "changed"
        return "armed" if self.control else "ready"

    def confirm(self, uid, action, revision, direct):
        if uid != self.owner or self.busy:
            raise ValueError
        hold = self.hold
        self.hold = None
        if action == "cancel":
            return
        if action == "monitor":
            self.control = False
        elif action == "control" and self.gate(direct) == "ready":
            self.control = True
            self.message = "linked"
        elif action == "hold" and self.gate(direct) == "armed":
            self.hold = (monotonic(), revision, direct)
        elif (
            action == "commit"
            and self.gate(direct) == "armed"
            and hold
            and hold[1:] == (revision, direct)
            and HOLD <= monotonic() - hold[0] <= HOLD + 1.0
        ):
            self.busy = True
            self.message = "sending"
            self.committed = monotonic()
            self.command = direct
        else:
            raise ValueError

    def state(self, direct):
        f = self.latest
        return {
            "demo": self.demo,
            "capable": self.capable,
            "connected": self.owner is not None,
            "message": self.message,
            "gate": self.gate(direct),
            "control": self.control,
            "busy": self.busy,
            "version": ".".join(map(str, f.version)) if f and f.version else "",
            "stable": bool(self.stable and f and f.fresh()),
            "q": np.round(np.rad2deg(f.pose.q), 2).tolist() if f else [],
            "claws": f.pose.claws if f else [],
            "seconds": direct.seconds if direct else None,
        }
