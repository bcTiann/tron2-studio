"""Run on the ROS 2 camera host with system Python. Read-only, no installation."""

import base64
import json
import math
import sys
import time
from collections import deque


def stamp(message):
    value = message.header.stamp
    return value.sec * 1_000_000_000 + value.nanosec


def main(options):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState

    rclpy.init(args=[])
    node = rclpy.create_node("tron2_pose_studio_snapshot")
    states, frames = deque(maxlen=500), deque(maxlen=5)
    try:
        node.create_subscription(JointState, options["joints"], states.append, qos_profile_sensor_data)
        node.create_subscription(CompressedImage, options["color"], frames.append, qos_profile_sensor_data)
        deadline = time.monotonic() + options["timeout"]
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if not states or not frames:
                continue
            frame = frames[-1]
            if abs(time.time_ns() - stamp(frame)) > 1_000_000_000 or stamp(states[-1]) < stamp(frame):
                continue
            state = min(states, key=lambda q: abs(stamp(q) - stamp(frame)))
            skew = abs(stamp(frame) - stamp(state)) / 1e6
            if skew > options["skew_ms"]:
                continue
            joints = {k: v for k, v in zip(state.name, state.position) if math.isfinite(v)}
            print(
                json.dumps(
                    dict(
                        joints=joints,
                        frame_id=frame.header.frame_id,
                        skew_ms=skew,
                        jpeg=base64.b64encode(frame.data).decode("ascii"),
                    )
                )
            )
            return
        raise SystemExit(2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
