"""One time-matched head image and joint sample over a trusted SSH connection."""

import base64
import json
import re
import shlex
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _ssh_error(message: str, stderr: bytes | None) -> str:
    """Keep the tail of the diagnostic, where SSH and Python report the cause."""
    text = (stderr or b"").decode("utf-8", errors="replace")
    summary = " ".join(text.split()).replace("```", "'''")
    if len(summary) > 240:
        summary = "…" + summary[-239:]
    return f"{message} · {summary}" if summary else message


def capture(host, config_path: Path):
    cfg = json.loads(config_path.read_text())
    source = cfg.get("capture", {})
    profile = config_path.parent / source.get("profile", "robot_profile.json")
    camera = json.loads(profile.read_text()).get("camera", {}) if profile.is_file() else {}
    setup = source.get("ros_setup", "/opt/ros/foxy/setup.bash")
    domain = int(source.get("ros_domain_id", 0))
    if not re.fullmatch(r"/opt/ros/[a-zA-Z0-9_-]+/setup\.bash", setup) or not 0 <= domain <= 232:
        raise ValueError("Expected a standard ROS distribution setup path and domain 0..232")
    cfg_remote = dict(
        color=source.get("color_topic")
        or camera.get("color_topic")
        or "/camera/top/color/image_raw/compressed",
        joints=source.get("joint_topic") or camera.get("joint_state_topic") or "/joint_states",
        skew_ms=min(
            100.0,
            float(source.get("max_state_skew_ms", 100)),
            float(cfg.get("quality", {}).get("max_state_skew_ms", 100)),
        ),
        timeout=min(30.0, float(source.get("timeout_s", 8))),
    )
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=5",
    ]
    if key := source.get("ssh_identity_file"):
        command += ["-o", "IdentitiesOnly=yes", "-i", str(config_path.parent / Path(key).expanduser())]
    options = shlex.quote(json.dumps(cfg_remote, allow_nan=False))
    script = f"source {setup} >&2 && export ROS_DOMAIN_ID={domain} && exec python3 - {options}"
    command += ["--", host, "bash --noprofile --norc -c " + shlex.quote(script)]
    try:
        result = subprocess.run(
            command,
            input=Path(__file__).with_name("ros_snapshot.py").read_bytes(),
            capture_output=True,
            timeout=cfg_remote["timeout"] + 9,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(_ssh_error("SSH timed out", error.stderr)) from error
    if result.returncode == 2:
        raise TimeoutError(_ssh_error("未收到同步画面，请检查 ROS 图像与关节话题。", result.stderr))
    if result.returncode:
        message = f"SSH exit {result.returncode}. Check SSH access, host key and ROS 2 environment."
        raise RuntimeError(_ssh_error(message, result.stderr))
    record = json.loads(result.stdout)
    jpeg = base64.b64decode(record.pop("jpeg"), validate=True)
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Bad compressed image")
    return frame, record
