"""Decode a saved LimX feedback record or take an explicit, read-only snapshot."""

import json
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import sleep

import numpy as np

from ..client import joint_values, version_tuple
from ..presets import Pose


@dataclass(frozen=True)
class Snapshot:
    pose: Pose
    observed_at: str
    firmware: str
    named: bool
    tcp_available: bool

    def caption(self):
        order = "" if self.named else " · 轴序按原索引"
        tcp = "" if self.tcp_available else " · 无 TCP 反馈"
        return f"{self.observed_at} · {self.firmware}{order}{tcp}"


def sample_pair(joint, claw):
    if not all(isinstance(block, dict) and block.get("result") == "success" for block in (joint, claw)):
        raise ValueError("关节或夹爪反馈不可用")
    q = joint_values(joint)
    opening = [claw.get(side + "_opening") for side in ("left", "right")]
    if not all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 100 for x in opening):
        raise ValueError("缺少有效的双侧夹爪开度")
    return Pose.read(q, opening)


def from_record(data, robot_id):
    if not isinstance(data, dict) or data.get("sn") != robot_id:
        raise ValueError("快照设备编号不匹配")
    joint = data.get("get_joint_state")
    pose = sample_pair(joint, data.get("get_limx_2fclaw_state"))
    version = version_tuple(data.get("software_version"))
    if not version or version[0] != 2:
        raise ValueError("快照缺少可识别的主控版本")
    when = datetime.fromisoformat(str(data.get("observed_at")))
    return Snapshot(
        pose,
        when.isoformat(sep=" ", timespec="seconds"),
        ".".join(map(str, version)),
        bool(joint.get("names")),
        isinstance(data.get("get_move_pose"), dict) and data["get_move_pose"].get("result") == "success",
    )


def load_snapshot(path, robot_id):
    return from_record(json.loads(Path(path).expanduser().read_text()), robot_id)


def read_snapshot(client):
    """Use two distinct frames. Never switch control mode or depend on a TCP measurement."""

    def frame():
        joint = client.request("request_get_joint_state", {})["data"]
        claw = client.request("request_get_limx_2fclaw_state", {})["data"]
        pose = sample_pair(joint, claw)
        stamps = [block.get("timestamp") for block in (joint, claw)]
        if not all(type(v) in (int, float) and isfinite(v) for v in stamps):
            raise ValueError("缺少状态时间戳")
        return pose, stamps, joint, claw

    try:
        client.connect()
        start, t0, _, _ = frame()
        sleep(0.15)
        end, t1, joint, claw = frame()
        if any(b <= a for a, b in zip(t0, t1, strict=True)):
            raise ValueError("关节或夹爪时间戳未更新，未采用快照")
        if np.max(np.abs(np.subtract(start.q, end.q))) > 0.005 or start.claws != end.claws:
            raise ValueError("两帧姿态不同，请在静止后重新读取")
        when = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            tcp = client.request("request_get_move_pose", {})["data"]
        except TimeoutError:
            tcp = None
        return from_record(
            {
                "sn": client.accid,
                "observed_at": when,
                "software_version": ".".join(map(str, client.wait_controller_version())),
                "get_joint_state": joint,
                "get_limx_2fclaw_state": claw,
                "get_move_pose": tcp,
            },
            client.accid,
        )
    finally:
        client.close()
