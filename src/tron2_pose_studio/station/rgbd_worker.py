"""ROS 2 Foxy side. Sent over SSH, no install, controller access or disk recordings."""

import json
import os
import struct
import subprocess
import threading
import time
import zlib
from collections import deque

CAMERAS = {"head": "top", "left_wrist": "left", "right_wrist": "right"}


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 1000000000 + t.nanosec


def camera_service(suffix):
    # This setup uses one independent systemd instance per camera. Respect an
    # already running ROS publisher and never modify automatic startup policy.
    if suffix not in CAMERAS.values():
        return
    unit = "limx-realsense-camera@" + suffix + ".service"
    try:
        state = subprocess.check_output(
            ["systemctl", "show", "-p", "ActiveState", "--value", unit], text=True, timeout=2
        ).strip()
        if state in ("inactive", "failed"):
            subprocess.run(
                ["systemctl", "--no-ask-password", "start", "--no-block", unit], timeout=3, check=True
            )
    except (OSError, subprocess.SubprocessError) as exc:
        print("Camera service unavailable", suffix, exc, flush=True)


def nearest(queue, t, limit):
    if queue:
        m = min(queue, key=lambda msg: abs(stamp(msg) - t))
        if abs(stamp(m) - t) <= limit:
            return m


def sample(name, channel, joints, last):
    colors = tuple(channel["rgb"])
    fallback = tuple(channel.get("resized", ()))
    if not colors and not fallback:
        return
    color = colors[-1] if colors else fallback[-1]
    if fallback and stamp(fallback[-1]) > stamp(color) + 100000000:
        color = fallback[-1]
    t = stamp(color)
    if t == last:
        return
    joint = nearest(joints, t, 100000000)
    if joint is None:
        return
    depth = nearest(tuple(channel["depth"]), t, 50000000)
    info = channel.get("info")
    ext = channel.get("ext")
    meta = {"name": name, "t": t, "joints": dict(zip(joint.name, joint.position)), "jpeg": len(color.data)}
    raw = b""
    if (
        depth is not None
        and info is not None
        and ext is not None
        and depth.encoding.lower() in ("16uc1", "mono16")
        and (depth.width, depth.height) == (info.width, info.height)
    ):
        meta.update(
            depth_t=stamp(depth),
            w=depth.width,
            h=depth.height,
            step=depth.step,
            big=bool(depth.is_bigendian),
            k=list(info.k),
            rot=list(ext.rotation),
            trans=list(ext.translation),
        )
        c = channel.get("color_info")
        if c is not None:
            meta.update(color_k=list(c.k), size=[c.width, c.height])
        raw = zlib.compress(depth.data, 1)
    meta["depth"] = len(raw)
    return meta, bytes(color.data) + raw


def main():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import rclpy
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

    rclpy.init()
    node = rclpy.create_node("studio_rgbd_" + str(os.getpid()))
    latched = QoSProfile(
        depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
    )
    channels = {}
    joints = deque(maxlen=100)
    node.create_subscription(JointState, "/joint_states", joints.append, qos_profile_sensor_data)

    def register(typ, topic, c, key, latch=False):
        def save(msg):
            c[key] = msg

        node.create_subscription(typ, topic, save, qos_profile_sensor_data)
        if latch:
            node.create_subscription(typ, topic, save, latched)

    extrinsics = {}
    for name, suffix in CAMERAS.items():
        c = channels[name] = {"rgb": deque(maxlen=1), "depth": deque(maxlen=4)}
        base = "/camera/" + suffix
        color = "/color/image_raw" if name == "head" else "/color/image_rect_raw"
        node.create_subscription(
            CompressedImage, base + color + "/compressed", c["rgb"].append, qos_profile_sensor_data
        )
        if name != "head":
            c["resized"] = deque(maxlen=1)
            node.create_subscription(
                CompressedImage,
                base + "/color/image_resized/compressed",
                c["resized"].append,
                qos_profile_sensor_data,
            )
        node.create_subscription(
            Image, base + "/depth/image_rect_raw", c["depth"].append, qos_profile_sensor_data
        )
        register(CameraInfo, base + "/depth/camera_info", c, "info", True)
        register(CameraInfo, base + "/color/camera_info", c, "color_info", True)
        extrinsics[base + "/extrinsics/depth_to_color"] = c

    def discover():
        for topic, types in node.get_topic_names_and_types():
            if topic in extrinsics and types:
                try:
                    typ = get_message(types[0])
                except (AttributeError, ImportError, ValueError):
                    continue
                register(typ, topic, extrinsics.pop(topic), "ext", True)

    node.create_timer(1.0, discover)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    last = {}
    start = time.monotonic()
    next_service = start + 3
    sent = 0
    try:
        while rclpy.ok():
            now = time.monotonic()
            if now >= next_service:
                for k in CAMERAS.values():
                    if not node.count_publishers("/camera/" + k + "/depth/image_rect_raw"):
                        threading.Thread(target=camera_service, args=(k,), daemon=True).start()
                next_service = now + 30
            meta, parts = [], []
            for name, c in channels.items():
                packet = sample(name, c, tuple(joints), last.get(name))
                if packet:
                    m, data = packet
                    last[name] = m["t"]
                    meta.append(m)
                    parts.append(data)
            if meta or now - sent > 0.35:
                header = json.dumps(meta, allow_nan=False).encode()
                out.write(struct.pack("!I", len(header)) + header + b"".join(parts))
                out.flush()
                sent = now
            time.sleep(max(0.001, 1 / 30 - (time.monotonic() - now)))
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
