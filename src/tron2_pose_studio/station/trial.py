"""Shared ServoJ streaming for Tron2 GUI and the standalone terminal runner."""

import argparse
import json
import signal
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from ..cli import models, parse_options
from ..client import Tron2OfficialClient
from ..reach.world import Scene
from .diagnostics import distribution
from .link import Monitor, frame, supported
from .trial_plan import HZ, START_RAD, prepare, require

SERVO = "request_servoj"
ACTION = "request_robot_action"
PERIOD = 1 / HZ


class Observer(Monitor):
    """Validate the connected device once. Latch subsequent controller faults."""

    info = None
    fault = None
    live = False

    def _on_notification(self, msg):
        title = msg["title"].lower()
        data = msg.get("data")
        if title == "notify_robot_info" and msg.get("accid") == self.accid and isinstance(data, dict):
            self.info = data
            if self.live:
                if data.get("motor") != "OK" or data.get("imu") != "OK":
                    self.fault = "Motor or IMU fault"
                elif data.get("working_mode_valid") is True and data.get("working_mode") != "developer_mode":
                    self.fault = "Controller left High Level Dev"
        elif title == "notify_invalid_request":
            self.fault = "Invalid request"
        elif title == "notify_servoj" and isinstance(data, dict):
            result = str(data.get("result", "")).lower()
            if result.startswith(("fail", "error", "reject")) or data.get("success") is False:
                self.fault = f"ServoJ rejected: {result or data.get('message', 'unknown')}"

    def ready(self, live):
        require(supported(self.wait_controller_version()), "Controller 2.8.7 or later required")
        self.live = live
        info = self.info or {}
        require(info.get("motor") == info.get("imu") == "OK", "Motor or IMU fault")
        if live:
            require(
                info.get("working_mode_valid") is True and info.get("working_mode") == "developer_mode",
                "High Level Dev required",
            )
        self.check()

    def check(self):
        require(not self._closed.is_set(), "Disconnected")
        require(self.fault is None, self.fault)


class TrialClient(Observer):
    """One reviewed move or one ServoJ sequence per connection."""

    sequence = ()
    index = 0
    action = None
    moving = False
    released = False

    def _send_request(self, title, data, guid):
        if (self.moving and title in ("request_movej", "request_movep", "request_movel")) or (
            self.action in ("unhold", "home") and title == ACTION and data == {"action": self.action}
        ):
            return Tron2OfficialClient._send_request(self, title, data, guid)
        return super()._send_request(title, data, guid)

    def _action(self, name):
        self.check()
        require(name in ("unhold", "home") and not self.index and not self.sequence, "Invalid action")
        if name == "home":
            self.index = 1
        else:
            require(not self.released, "Release already used")
            self.released = True
        self.action = name
        try:
            reply = self.request(ACTION, {"action": name})
            ack = reply.get("data", {})
            require(
                reply.get("accid") == self.accid
                and ack.get("action") == name
                and ack.get("result") == "success",
                f"{name}: {ack.get('message') or ack.get('result') or 'No acknowledgement'}",
            )
            return ack
        finally:
            self.action = None

    def release_once(self):
        self._action("unhold")

    def home_once(self):
        return self._action("home")

    def move_j(self, arm_q14, duration_sec):
        return self._once(super().move_j, arm_q14, duration_sec)

    def move_p(self, side, tcp, duration_sec):
        return self._once(super().move_p, side, tcp, duration_sec)

    def move_l(self, side, tcp, duration_sec):
        return self._once(super().move_l, side, tcp, duration_sec)

    def _once(self, method, *args):
        self.check()
        require(not self.index and not self.sequence, "Command already issued")
        self.index = 1
        self.moving = True
        try:
            return method(*args)
        finally:
            self.moving = False

    def send_next(self, row):
        require(
            self.index < len(self.sequence) and self.sequence[self.index] is row,
            "Unexpected sample",
        )
        self.check()
        self.index += 1
        Tron2OfficialClient._send_request(self, SERVO, {"filter_ratio": 1.0, "q": row}, str(uuid.uuid4()))


def preflight(client):
    """Read opening for geometry only before planning."""
    client.check()
    sample = frame(client)
    require(sample.identified, "Unknown device")
    return sample


def controller_info(args):
    # High Level Dev remains active even when the arms are in ST_HOLDING.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://{args.robot_host}:8888/get_robot_info", timeout=2) as r:
        return json.load(r)


def check_unlocked(args):
    device = controller_info(args)
    require(
        device.get("sn") == args.robot_id and device.get("robot_state") == "ST_DEVED",
        f"Arm state {device.get('robot_state')} on controller. No motion sent.",
    )


def confirm():
    return input("执行上方轨迹？ / Execute this trajectory? [y/N] ").strip().lower() in {"y", "yes"}


def run_stream(client, commands, start, cancel, log, live):
    """Send the selected samples once, in order. No feedback-based control loop."""
    require(
        commands.ndim == 2
        and commands.shape[1] == 16
        and len(commands) > 1
        and np.isfinite(commands).all()
        and max(abs(commands[0] - start.pose.q)) <= START_RAD,
        "Stale start",
    )
    rows = commands.tolist()
    if live:
        require(
            isinstance(client, TrialClient) and not client.sequence and not client.index, "Trial already used"
        )
        client.sequence = rows
    log.update(sent=[], result="running", method="ServoJ")
    epoch = due = time.monotonic()
    try:
        for row in rows:
            require(not cancel.wait(max(0, due - time.monotonic())), "Operator stop")
            issued = time.monotonic()
            if live:
                client.send_next(row)
            else:
                json.dumps(row, allow_nan=False)
            log["sent"].append([issued - epoch, row])
            due += PERIOD
            now = time.monotonic()
            if due - now < PERIOD / 2:
                due = now + PERIOD
        # Allow the receiver to report an asynchronous rejection of the last sample.
        if live:
            cancel.wait(0.1)
            client.check()
        log["result"] = "stream_complete" if live else "rehearsed"
    except BaseException:
        log["result"] = "aborted"
        raise
    finally:
        log["interval_ms"] = distribution(np.diff([s[0] for s in log["sent"]]) * 1000)
        log["motion_attempts"] = client.index if live else 0


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--run-once", action="store_true")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--full-path", action="store_true")
    scope.add_argument("--trial-deg", type=float)
    parser.add_argument("--speed-percent", type=int)
    options, rest = parser.parse_known_args()
    live = options.run_once
    args = parse_options(rest)
    require(
        args.bundle and args.studio and not args.offline and args.enable_motion == live,
        "Use --studio with --read-only or --enable-motion --run-once",
    )
    require(not live or sys.stdin.isatty(), "Operator terminal required")
    calibration, _, _ = models(args)
    scene = Scene.load(args.collision_xml, calibration)
    plan = json.loads(options.proposal.read_bytes())
    client = (TrialClient if live else Observer)(
        args.robot_host, args.robot_port, args.robot_id, timeout_sec=2
    )
    cancel = threading.Event()
    args.reach_cache.mkdir(parents=True, exist_ok=True)
    path = args.reach_cache / datetime.now().strftime("trial-%Y%m%d-%H%M%S-%f.json")
    log = {
        "schema": "tron2.stream.v2",
        "live": live,
        "result": "blocked",
        "motion_attempts": 0,
        "plan": plan,
        "started": datetime.now().astimezone().isoformat(),
    }
    print("Log", path, flush=True)
    with path.open("x") as output:
        try:
            client.connect()
            client.ready(live)
            preview = preflight(client)

            def build(pose):
                return prepare(
                    plan,
                    scene,
                    args.robot_id,
                    pose,
                    trial_deg=options.trial_deg,
                    percent=options.speed_percent,
                )

            commands, summary = build(preview.pose)
            print(summary, flush=True)
            if live:
                print("实机运动 · 请确认现场净空、空载、急停可用且无其他控制源。Ctrl+C 只停止后续发帧。")
                if not confirm():
                    log["result"] = "cancelled"
                    return
                check_unlocked(args)
            current = preflight(client)
            if current.pose != preview.pose:
                commands, summary = build(current.pose)
            log["trial"] = summary
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: cancel.set())
            start = preflight(client)
            require(max(abs(np.subtract(start.pose.q, plan["q"]))) <= START_RAD, "Start changed. Replan.")
            run_stream(client, commands, start, cancel, log, live)
        except BaseException as exc:
            log["error"] = str(exc)
            raise
        finally:
            client.close()
            json.dump(log, output, allow_nan=False)
            print({k: log.get(k) for k in ("result", "motion_attempts", "interval_ms", "error")})


if __name__ == "__main__":
    main()
