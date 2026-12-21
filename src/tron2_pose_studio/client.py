"""WebSocket client for the LimX TRON2 controller protocol."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import websocket

# Internal preset/FK order and legacy unnamed feedback. MoveH has its own wire order.
PROTOCOL_JOINT_NAMES: tuple[str, ...] = (
    "proximal_pitch_L_Joint",
    "proximal_roll_L_Joint",
    "proximal_yaw_L_Joint",
    "elbow_L_Joint",
    "wrist_yaw_L_Joint",
    "wrist_pitch_L_Joint",
    "wrist_roll_L_Joint",
    "proximal_pitch_R_Joint",
    "proximal_roll_R_Joint",
    "proximal_yaw_R_Joint",
    "elbow_R_Joint",
    "wrist_yaw_R_Joint",
    "wrist_pitch_R_Joint",
    "wrist_roll_R_Joint",
    "head_pitch_Joint",
    "head_yaw_Joint",
)


def version_tuple(value):
    """Parse LimX notify_robot_info.sw_version, keeping the firmware build separate."""
    match = re.fullmatch(r"(?:robot-tron2-r-)?(\d+)\.(\d+)\.(\d+)(?:\.\d+)?", str(value))
    if match is None:
        return None
    return tuple(map(int, match.groups()))


def joint_values(data):
    """Keep the internal [pitch, yaw] convention independent of request_moveh."""
    if not isinstance(data, dict) or data.get("result", "success") != "success":
        raise RuntimeError("Joint feedback unavailable")
    q = data.get("q")
    if (
        not isinstance(q, list)
        or len(q) != 16
        or not all(type(x) in (float, int) and math.isfinite(x) for x in q)
    ):
        raise RuntimeError("Expected 16 finite joint values")
    names = data.get("names", [])
    if names != []:
        if (
            not isinstance(names, list)
            or len(names) != 16
            or not all(isinstance(n, str) for n in names)
            or set(names) != set(PROTOCOL_JOINT_NAMES)
        ):
            raise RuntimeError("Unknown joint names or incomplete feedback")
        mapped = dict(zip(names, q, strict=True))
        q = [mapped[n] for n in PROTOCOL_JOINT_NAMES]
    return np.asarray(q, dtype=np.float64)


class Tron2MotionRejection(RuntimeError):
    """The controller returned a valid response declining a motion."""

    def __init__(self, motion: str, response: dict[str, Any]) -> None:
        self.response = response
        super().__init__(f"{motion} rejected by controller: {response}")


class Tron2JointLimitRejection(Tron2MotionRejection):
    """A declined motion whose response identifies a joint position limit."""

    def __init__(
        self,
        motion: str,
        response: dict[str, Any],
        *,
        joint_index: int | None = None,
        planned_point: str | None = None,
    ) -> None:
        super().__init__(motion, response)
        self.joint_index = joint_index
        self.planned_point = planned_point


_MOVE_J_POSITION_LIMIT = re.compile(r"(?:WARN:\s*)?moveJ joint\[(?P<joint>\d+)\] out of range", re.IGNORECASE)


def _raise_if_motion_rejected(
    motion: str,
    data: dict[str, Any],
    position_limit_message: re.Pattern[str] | None = None,
) -> None:
    result = data.get("result")
    if result == "success":
        return
    message = data.get("message")
    if not (isinstance(result, str) and result and isinstance(message, str) and message):
        raise RuntimeError(f"Invalid {motion} response from controller: {data}")
    limit = position_limit_message.fullmatch(message.strip()) if position_limit_message is not None else None
    if limit is not None:
        raise Tron2JointLimitRejection(
            motion, data, joint_index=int(limit["joint"]), planned_point=limit.groupdict().get("point")
        )
    raise Tron2MotionRejection(motion, data)


@dataclass
class Tron2MovePose:
    left_pos: np.ndarray  # (3,) in base_Link frame (meters)
    left_quat: np.ndarray  # (4,) wxyz
    right_pos: np.ndarray  # (3,) in base_Link frame (meters)
    right_quat: np.ndarray  # (4,) wxyz


class Tron2OfficialClient:
    """Thread-safe WebSocket client for LimX Tron2_controller (ws://host:5000)."""

    def __init__(
        self,
        host: str,
        port: int,
        accid: str,
        timeout_sec: float = 5.0,
    ) -> None:
        self.url = f"ws://{host}:{port}"
        self.accid = accid
        self.timeout_sec = timeout_sec

        self._ws: websocket.WebSocket | None = None
        self._recv_thread: threading.Thread | None = None
        self._closed = threading.Event()
        self._cond = threading.Condition()
        self._send_lock = threading.Lock()
        self.controller_version = None
        self._pending_requests: dict[str, str] = {}
        self._head_results: dict[str, dict[str, Any]] = {}
        self._responses: dict[str, dict[str, Any]] = {}

    def connect(self) -> None:
        self.controller_version = None
        self._ws = websocket.create_connection(self.url, timeout=self.timeout_sec)
        self._closed.clear()
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def close(self) -> None:
        self._closed.set()
        with self._cond:
            self._cond.notify_all()
        if self._ws is not None:
            try:
                self._ws.close()
            except (OSError, websocket.WebSocketException):
                pass
            self._ws = None
        if self._recv_thread is not None and self._recv_thread.is_alive():
            self._recv_thread.join(timeout=1.0)

    def _on_notification(self, msg: dict[str, Any]) -> None:
        """Optional, nonblocking observer. Called before request correlation."""

    def _recv_loop(self) -> None:
        ws = self._ws
        while ws is not None and self._ws is ws and not self._closed.is_set():
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except (OSError, websocket.WebSocketException):
                break
            if not raw:
                break
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict) or msg.get("accid") not in (None, "", self.accid):
                continue
            title = str(msg.get("title", ""))
            if title.startswith("notify_"):
                self._on_notification(msg)
            guid = msg.get("guid")
            with self._cond:
                if title == "notify_robot_info" and isinstance(msg.get("data"), dict):
                    if "sw_version" in msg["data"]:
                        self.controller_version = version_tuple(msg["data"]["sw_version"])
                        self._cond.notify_all()
                    continue
                if not isinstance(guid, str) or guid not in self._pending_requests:
                    continue
                expected = self._pending_requests[guid]
                if title == expected:
                    self._responses.setdefault(guid, msg)
                elif title == "notify_moveh_result" and expected == "response_moveh":
                    # The terminal packet can arrive before the caller wakes up for the ack.
                    self._head_results.setdefault(guid, msg)
                self._cond.notify_all()
        with self._cond:
            if self._ws is ws:
                self._closed.set()
                self._cond.notify_all()

    def _send_request(self, title: str, data: dict[str, Any] | None, guid: str) -> None:
        payload = {
            "accid": self.accid,
            "title": title,
            "timestamp": int(time.time() * 1000),
            "guid": guid,
            "data": data or {},
        }
        with self._send_lock:
            ws = self._ws
            if ws is None or self._closed.is_set():
                raise RuntimeError("Tron2OfficialClient is not connected.")
            ws.send(json.dumps(payload, ensure_ascii=False))

    def request(
        self, title: str, data: dict[str, Any] | None = None, timeout_sec: float | None = None
    ) -> dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("Tron2OfficialClient is not connected.")
        if not title.startswith("request_"):
            raise ValueError(f"Expected title starting with 'request_', got: {title}")

        guid = str(uuid.uuid4())
        expected_title = "response_" + title[len("request_") :]
        with self._cond:
            self._pending_requests[guid] = expected_title
        try:
            self._send_request(title, data, guid)
            timeout = timeout_sec or self.timeout_sec
            with self._cond:
                if (
                    not self._cond.wait_for(
                        lambda: guid in self._responses or self._closed.is_set(), timeout=timeout
                    )
                    or guid not in self._responses
                ):
                    raise TimeoutError(f"Missing {expected_title} (guid={guid})")
                response = self._responses[guid]
                ack = response.get("data", {})
                if title != "request_moveh" or ack.get("result") != "accepted":
                    return response
                duration = ack.get("time", (data or {}).get("time"))
                if type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0:
                    raise RuntimeError("MoveH accepted with invalid duration")
                if (
                    not self._cond.wait_for(
                        lambda: guid in self._head_results or self._closed.is_set(),
                        timeout=timeout + max(0.5, duration),
                    )
                    or guid not in self._head_results
                ):
                    raise TimeoutError("MoveH 已受理，未收到完成通知，状态未知")
                return self._head_results[guid]
        finally:
            with self._cond:
                self._pending_requests.pop(guid, None)
                self._responses.pop(guid, None)
                self._head_results.pop(guid, None)

    def wait_controller_version(self):
        with self._cond:
            self._cond.wait_for(
                lambda: self.controller_version is not None or self._closed.is_set(), timeout=self.timeout_sec
            )
            if not self.controller_version:
                raise RuntimeError("未收到可识别的主控版本")
            return self.controller_version

    def get_joint_state(self) -> np.ndarray:
        return joint_values(self.request("request_get_joint_state", {}).get("data", {}))

    def get_move_pose(self) -> Tron2MovePose:
        """Return current dual-arm TCP poses in base_Link frame."""
        resp = self.request("request_get_move_pose", {})
        data = resp.get("data", {})
        if data.get("result", "success") != "success":
            raise RuntimeError(f"TCP 状态不可用 · {data.get('result')}")
        pose = Tron2MovePose(
            left_pos=np.asarray(data["left_position"], dtype=np.float64),
            left_quat=np.asarray(data["left_quat"], dtype=np.float64),
            right_pos=np.asarray(data["right_position"], dtype=np.float64),
            right_quat=np.asarray(data["right_quat"], dtype=np.float64),
        )

        for pos, quat in ((pose.left_pos, pose.left_quat), (pose.right_pos, pose.right_quat)):
            if (
                pos.shape != (3,)
                or quat.shape != (4,)
                or not np.isfinite(pos).all()
                or not np.isclose(np.linalg.norm(quat), 1, atol=1e-3)
            ):
                raise ValueError("Expected finite TCP positions and unit quaternions")
        return pose

    def get_gripper_state(self) -> dict[str, Any]:
        """Return the controller's actual left and right claw feedback."""
        data = self.request("request_get_limx_2fclaw_state")["data"]
        if data.get("result") != "success":
            raise RuntimeError(f"Gripper feedback rejected by controller: {data}")
        return data

    def set_gripper(self, side: str, opening: int, speed: int = 50, force: int = 50) -> dict[str, Any]:
        return self.command_grippers({side: (opening, speed, force)})

    def set_grippers(self, left_opening: int, right_opening: int, speed: int = 50, force: int = 50) -> dict[str, Any]:
        return self.command_grippers({"left": (left_opening, speed, force), "right": (right_opening, speed, force)})

    def command_grippers(self, commands: dict[str, tuple[int, int, int]]) -> dict[str, Any]:
        """Send independent OEM opening, speed, force settings in one request."""
        if not commands or commands.keys() - {"left", "right"}:
            raise ValueError("Expected left or right gripper")
        targets = {}
        for side, values in commands.items():
            if len(values) != 3 or any(type(v) is not int or not 0 <= v <= 100 for v in values):
                raise ValueError("Expected integer gripper commands in 0..100")
            for name, value in zip(("opening", "speed", "force"), values):
                targets[f"{side}_{name}"] = value
        data = self.request("request_set_limx_2fclaw_cmd", targets)["data"]
        if data.get("result") != "success" or data.get("success") is False:
            raise Tron2MotionRejection("Gripper", data)
        return data

    def move_p(self, side, tcp, duration_sec):
        """A single absolute SDK TCP in base_Link, metres followed by wxyz."""
        pos = list(map(float, tcp))
        if side not in ("left", "right") or len(pos) != 7 or not all(map(math.isfinite, pos)):
            raise ValueError("Invalid MoveP pose")
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            raise ValueError("Invalid MoveP duration")
        payload = {"target_group": int(side == "right"), "time": float(duration_sec), "pos": pos}
        data = self.request("request_movep", payload).get("data", {})
        _raise_if_motion_rejected("MoveP", data)
        return data

    def move_l(self, side, tcp, duration_sec):
        """Single absolute SDK TCP waypoint, base_Link metres and wxyz."""
        pos = list(map(float, tcp))
        if side not in ("left", "right") or len(pos) != 7 or not all(map(math.isfinite, pos)):
            raise ValueError("Invalid MoveL pose")
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            raise ValueError("Invalid MoveL duration")
        waypoint = {"target_group": int(side == "right"), "execution_duration": float(duration_sec),
                    "execution_speed": 0., "execution_acc": 0., "blending_radius": 0., "poses": pos}
        data = self.request("request_movel", {"waypoints": [waypoint]}).get("data", {})
        _raise_if_motion_rejected("MoveL", data)
        return data

    def move_j(self, arm_q14: list[float] | np.ndarray, duration_sec: float = 2.5) -> dict[str, Any]:
        """Send official MoveJ (14 arm joints in rad) and return server response data."""
        joint = [float(x) for x in arm_q14]
        if len(joint) != 14:
            raise ValueError(f"MoveJ expects 14 arm joints, got {len(joint)}")
        if not all(map(math.isfinite, joint)) or not math.isfinite(duration_sec) or duration_sec <= 0:
            raise ValueError("Expected finite angles and a positive duration")
        resp = self.request("request_movej", {"time": float(duration_sec), "joint": joint})
        data = resp.get("data", {})
        _raise_if_motion_rejected("MoveJ", data, _MOVE_J_POSITION_LIMIT)
        return data

    def head_command(self, head_q2):
        pitch, yaw = map(float, head_q2)
        if not (-0.785 <= pitch <= 1.047 and -1.57 <= yaw <= 1.57):
            raise ValueError("MoveH angle outside controller bounds")
        version = self.controller_version
        if not version or version[0] != 2:
            raise RuntimeError("未识别 TRON2 主控版本，已阻止 MoveH")
        return [yaw, pitch] if version >= (2, 7, 3) else [pitch, yaw]

    def move_h(self, head_q2: list[float] | np.ndarray, duration_sec: float = 2.5) -> dict[str, Any]:
        """Input is always pitch/yaw. Adapt the wire order only at the SDK boundary."""
        joint = [float(value) for value in head_q2]
        duration = float(duration_sec)
        if len(joint) != 2 or not all(math.isfinite(value) for value in joint):
            raise ValueError("MoveH expects two finite joint angles in pitch/yaw order")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("MoveH expects a finite positive duration")
        response = self.request("request_moveh", {"time": duration, "joint": self.head_command(joint)})
        data = response.get("data", {})
        if response.get("title") == "notify_moveh_result" and data.get("result") != "success":
            raise Tron2MotionRejection("MoveH", data)
        _raise_if_motion_rejected("MoveH", data)
        return data
