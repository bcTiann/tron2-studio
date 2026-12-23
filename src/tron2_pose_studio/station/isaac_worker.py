"""RoboDojo side of Tron2 GUI's SSH connection. Run only inside Isaac Lab."""

import json
import os
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

CAMERAS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
AXES = ("proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
DT = 1 / 300
STRIDE = 20


def send(stream, header, payload=()):
    data = json.dumps(dict(header, sizes=list(map(len, payload))), allow_nan=False).encode()
    buf = memoryview(struct.pack("!I", len(data)) + data + b"".join(payload))
    while len(buf):
        buf = buf[stream.write(buf) :]


def latest(mailbox, item):
    try:
        mailbox.put_nowait(item)
    except queue.Full:
        try:
            mailbox.get_nowait()
        except queue.Empty:
            pass
        mailbox.put_nowait(item)


def color_tiles(bgr, prior):
    """Intra-code changed 16px blocks. Compare to last transmitted pixels,
    so a sequence of small changes never accumulates unnoticed."""
    if prior is not None:
        delta = cv2.absdiff(bgr, prior)
        diff = cv2.cvtColor(delta, cv2.COLOR_BGR2GRAY)
        # Ignore sub-JPEG render noise. Also test peak contrast so thin
        # edges, e.g. a closing finger, do not disappear in the mean.
        mean = cv2.resize(diff, (40, 30), interpolation=cv2.INTER_AREA)
        peak = cv2.dilate(diff, np.ones((16, 16), np.uint8))[8::16, 8::16]
        changed = (mean >= 3) | (peak >= 32)
        rows, cols = np.nonzero(changed)
        if len(rows) == 0:
            return b"=", prior
        if len(rows) < 900:
            blocks = bgr.reshape(30, 16, 40, 16, 3).swapaxes(1, 2)
            patches = blocks[rows, cols]
            reference = prior.copy()
            reference.reshape(30, 16, 40, 16, 3).swapaxes(1, 2)[rows, cols] = patches
            # Pad to an integral number of rows of 16 blocks.
            count = (len(rows) + 15) // 16
            packed = np.zeros((count * 16, 16, 16, 3), np.uint8)
            packed[: len(rows)] = patches
            image = packed.reshape(count, 16, 16, 16, 3).swapaxes(1, 2).reshape(count * 16, 256, 3)
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
            return b"T" + np.packbits(changed).tobytes() + jpeg.tobytes(), reference
    return b"J" + cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), bgr


def encode_view(view, previous):
    import zlib

    color, z = view
    bgr = cv2.cvtColor(color, cv2.COLOR_RGBA2BGR)
    mm = cv2.multiply(z, 1000.0, dtype=cv2.CV_16U)
    mm[(z >= 10) | (~np.isfinite(z))] = 0
    rgb, reference = color_tiles(bgr, previous[0] if previous else None)
    if previous is not None:
        prev_mm = previous[1]
        if np.array_equal(mm, prev_mm):
            return (rgb, b"="), (reference, mm)
        delta = cv2.bitwise_xor(mm, prev_mm)
        encoded = zlib.compress(memoryview(delta), 2)
        if len(encoded) < 85000:
            return (rgb, b"X" + encoded), (reference, mm)
    # Predict along scanlines on key frames. Separate low/high bytes for
    # DEFLATE. Unsigned wrap is reversible even at sharp object boundaries.
    change = mm.copy()
    change[:, 1:] -= mm[:, :-1]
    payload = np.ascontiguousarray(change.view(np.uint8).reshape(-1, 2).T)
    return (rgb, b"D" + zlib.compress(memoryview(payload), 2)), (reference, mm)


def video_loop(server, cameras, stop):

    with ThreadPoolExecutor(3) as pool:
        while not stop.is_set():
            try:
                peer, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with peer:
                peer.settimeout(12)
                previous = [None] * 3
                episode = None
                with peer.makefile("wb", buffering=0) as output:
                    try:
                        while not stop.is_set():
                            try:
                                header, views = cameras.get(timeout=0.3)
                            except queue.Empty:
                                continue
                            if header["episode"] != episode:
                                previous = [None] * 3
                                episode = header["episode"]
                            results = list(pool.map(encode_view, views, previous))
                            payload = [part for pair, _ in results for part in pair]
                            send(output, header, payload)
                            # Backpressure reaches the encoder, not just the
                            # SSH send queue. While waiting, keep one latest view.
                            if peer.recv(1) != b"+":
                                break
                            previous = [pair for _, pair in results]
                    except OSError:
                        continue


def transmit(stream, states, cameras, stop):
    """Send joint feedback immediately. The video relay uses a private session socket."""
    import socket
    import tempfile

    try:
        with (
            tempfile.TemporaryDirectory(prefix="tron2-", dir="/tmp") as session,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        ):
            path = session + "/rgbd"
            server.bind(path)
            server.listen(1)
            server.settimeout(0.3)
            threading.Thread(target=video_loop, args=(server, cameras, stop), daemon=True).start()
            first = True
            while not stop.is_set():
                try:
                    packet = states.get(timeout=0.1)
                except queue.Empty:
                    continue
                send(stream, dict(packet, video=path) if first else packet)
                first = False
    finally:
        stop.set()


def unpack_rows(msg):
    if "packed" in msg:
        import base64
        import zlib

        raw = zlib.decompress(base64.b64decode(msg.pop("packed"), validate=True))
        msg["rows"] = np.frombuffer(raw, dtype="<f4").reshape(-1, msg.pop("cols"))
    return msg


def listen(pipe, commands, stop):
    try:
        while line := pipe.readline(32_000_000):
            msg = json.loads(line)
            if msg == "quit":
                break
            commands.put(unpack_rows(msg))
    finally:
        stop.set()


def capture(env, render=True):
    if render:
        env.obs_manager.render_for_capture()
    frames = env.capture_manager.step(env_ids=[0])
    # Isaac reuses the render buffers on the next capture.
    views = []
    for data in frames:
        key = "distance_to_image_plane" if "distance_to_image_plane" in data else "depth"
        views.append((data["rgb"][0]["data"].copy(), data[key][0]["data"].squeeze().copy()))
    return views


def dispatch_axes(changes, driver, head, settings=None):
    """Issue each command once. The simulator advances the selected drives."""
    goal = driver.pos[head].copy()
    for key, value in changes.items():
        if key not in ("0", "1", "2", "3") or not np.isfinite(value):
            raise ValueError("Invalid auxiliary axis")
        i = int(key)
        if i < 2:
            goal[i] = np.deg2rad(value)
        else:
            speed, force = (settings or {}).get(key, (50, 50))
            driver.fingers.command(i - 2, value, speed, force)
    if "0" in changes or "1" in changes:
        driver.move_head(goal)


def robot_targets(env):
    """After reset, read the newly initialized drives, including head and grippers."""
    from env.robot_manager.robot_config.tron2_gripper import Tron2Grippers

    bot = env.robot_manager.robot_key[0]
    names = [f"{axis}_{s}_Joint" for s in "LR" for axis in AXES] + ["head_pitch_Joint", "head_yaw_Joint"]
    ids = [bot.joint_names.index(k) for k in names]
    grippers = Tron2Grippers(bot.joint_names)
    target = bot.data.joint_pos_target.clone()
    return bot, ids, grippers, target


def flush_camera_history(env):
    """Discard RTX temporal history across a discontinuous layout change."""
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    # A render-only camera cut, with physics paused. Restore the exact camera
    # transforms before any image is captured or sent over the bridge.
    saved = []
    try:
        for cam in env.capture_manager.cameras[0]:
            prim = stage.GetPrimAtPath(cam.prim_path)
            xf = UsdGeom.Xformable(prim)
            order = xf.GetXformOpOrderAttr()
            saved.append((prim, order, order.Get()))
            xf.AddRotateYOp(opSuffix="studioCut").Set(180.0)
        for _ in range(3):
            env.render()
    finally:
        for prim, order, original in saved:
            order.Set(original)
            prim.RemoveProperty("xformOp:rotateY:studioCut")
    for _ in range(3):
        env.render()


def stream_scene(env, channel, commands, stop):
    import carb.settings
    import torch

    sim = env.sim
    if (
        sim.physics_dt != 0.004
        or sim.cfg.decimation != 1
        or list(env.capture_manager.camera_names[0]) != CAMERAS
    ):
        raise RuntimeError("Expected one 250 Hz TRON2 with head and wrist cameras")
    if env.physics_interface.get_overwrite_gpu_setting() != 0 or not sim.cfg.sim.use_fabric:
        raise RuntimeError("CPU PhysX and Fabric required")
    cfg = carb.settings.get_settings()
    cfg.set_bool("/app/runLoops/main/rateLimitEnabled", False)
    for key in ("/rtx/reflections/enabled", "/rtx/indirectDiffuse/enabled", "/rtx/translucency/enabled"):
        cfg.set_bool(key, False)
    cfg.set_int("/rtx/post/aa/op", 0)
    layout = episode = 0
    count = len(env.seed_manager.seed_list)
    bot, ids, grippers, target = robot_targets(env)
    states, cameras = queue.Queue(4), queue.Queue(1)
    writer = threading.Thread(target=transmit, args=(channel, states, cameras, stop), daemon=True)
    writer.start()
    head = ids[14:]
    step = command = 0
    anchor = time.monotonic()
    ctx = sim.sim
    from env.robot_manager.robot_config.tron2_gripper import opening_from_drive

    def block():
        nonlocal step, command, settling
        arm = driver.arm
        for _ in range(STRIDE):
            while not pending.empty():
                msg = pending.get_nowait()
                command = msg["id"]
                if not arm.head_active:
                    arm.head_error = None
                if not arm.active and "quick" in msg:
                    arm.error = None
                if "quick" in msg:
                    dispatch_axes(msg["quick"], driver, head, msg.get("grip"))
                elif msg.get("method") == "MoveP":
                    arm.move_p(msg["side"], msg["tcp"], msg["duration"])
                elif msg.get("method") == "MoveL":
                    arm.move_l(msg["side"], msg["tcp"], msg["duration"])
                elif not len(msg["rows"]):
                    arm.stop()
                    settling = 48
                else:
                    rows = np.asarray(msg["rows"], dtype=np.float32)
                    if rows.ndim != 2 or rows.shape[1] not in (14, 18) or not np.isfinite(rows).all():
                        raise ValueError("Invalid simulation setpoints")
                    arm.start(msg["method"], rows, msg["duration"])
                    if msg.get("aux"):
                        dispatch_axes(msg["aux"], driver, head, msg.get("grip"))
            driving = arm.active
            driver.advance(target)
            if driving:
                settling = 48 if not arm.error else 0
            elif settling:
                settling -= 1
            step += 1
            if step % 5 == 0:
                actual = opening_from_drive(driver.pos[grippers.drives])
                packet = dict(
                    step=step, stamp=time.time_ns(), q=driver.pos[ids].tolist(),
                    claws=np.clip(100*actual,0,100).astype(float).round(1).tolist(),
                    clawTargets=[c[0] for c in driver.fingers.commands],
                    gripperCommands=driver.fingers.commands.copy(), command=command, episode=episode,
                    layout=layout, layouts=count, armMode=arm.mode, motionError=arm.error or arm.head_error,
                    headReceipt=arm.head_receipt,
                    controller=getattr(arm, "label", "LimX Arm + Head 2.8.7"), armReceipt=arm.receipt,
                    moving=bool(settling or driver.fingers.moving or arm.head_active or arm.active), elapsed=time.monotonic()-anchor,
                )
                latest(states, packet)
        return packet

    pending = queue.Queue()
    driver = sim.tron2_arm
    settling = 0
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(block)
        deadline = time.monotonic()
        while not stop.is_set():
            packet = future.result()
            sim.scene.update(dt=STRIDE*DT)
            # Load only at a physics barrier. Never pair an old frame with new joints.
            reset = False
            while True:
                try:
                    msg = commands.get_nowait()
                except queue.Empty:
                    break
                if "layout" in msg:
                    layout, episode = msg["layout"], msg["id"]
                    command = episode
                    settling = 0
                    pending = queue.Queue()
                    env.release_tron2()
                    reset_episode(env, bot, layout)
                    flush_camera_history(env)
                    bot, ids, grippers, target = robot_targets(env)
                    head = ids[14:]
                    driver = sim.tron2_arm
                    reset = True
                    deadline = time.monotonic()
                else:
                    pending.put(msg)
            if reset:
                future = pool.submit(block)
                continue
            ctx.forward()
            ctx.set_setting("/app/player/playSimulations", False)
            try:
                future = pool.submit(block)
                ctx._app.update()
            finally:
                ctx.set_setting("/app/player/playSimulations", True)
            latest(cameras, (packet, capture(env, render=False)))
            deadline += STRIDE*DT
            now = time.monotonic()
            if now < deadline:
                time.sleep(deadline-now)
            elif now - deadline > STRIDE*DT:
                deadline = now


def reset_episode(env, bot, layout):
    """Restore the simulation state before RoboDojo starts settling objects."""
    from utils.cluttered_generator import UnStableError

    # RobotManager resets the drive targets only. A soft reset must not sweep
    # the arm back from the previous grasp through the newly loaded objects.
    for attempt in range(2):
        q, dq = bot.data.default_joint_pos, bot.data.default_joint_vel
        bot.write_joint_state_to_sim(q, dq)
        bot.set_joint_position_target(q)
        bot.set_joint_velocity_target(dq)
        try:
            reset_studio_scene(env, layout)
            return
        except UnStableError:
            if attempt:
                raise
            print("Retrying unstable scene with the same layout", flush=True)


def reset_studio_scene(env, layout_index=0):
    """Omit the external camera stand from this Tron2 GUI session's saved layout."""
    seeds = env.seed_manager
    if type(layout_index) is not int or not 0 <= layout_index < len(seeds.seed_list):
        raise ValueError("Invalid RoboDojo layout index")
    # Select an entry in the filtered list, not a filename or the next eval batch.
    seeds.idx = layout_index
    load = seeds.get_seed_scene_info

    def studio_layout(seed):
        # EvalEnv.reset replays JSON, independently of the default scene YAML.
        # Only filter the static fixture; never export layout data to the client.
        layout = load(seed)
        if "camera_stand" not in layout.get("Geometry", {}):
            return layout
        geometry = dict(layout["Geometry"])
        del geometry["camera_stand"]
        return {**layout, "Geometry": geometry}

    env.env_seeds = seeds.get_seeds(max_count=1)
    seeds.get_seed_scene_info = studio_layout
    try:
        env.reset(seed=env.env_seeds)
    finally:
        seeds.get_seed_scene_info = load


def main():
    # The environment factory configures all assets and calibrated cameras; no evaluation loop is entered.
    from src.eval_client import main as entry  # isort: skip
    from omegaconf import OmegaConf

    import sys
    import carb.settings
    import torch
    from omni.physx.bindings import _physx as pb
    sys.setswitchinterval(0.00025)
    carb.settings.get_settings().set_int(pb.SETTING_NUM_THREADS, 0)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    stream = os.fdopen(3, "wb", buffering=0)
    commands, stop = queue.Queue(), threading.Event()
    threading.Thread(target=listen, args=(os.fdopen(4, "rb"), commands, stop), daemon=True).start()
    create = entry.create_eval_env

    class Finished(Exception):
        pass

    def run(cfg, app, **kwargs):
        OmegaConf.update(cfg.sim, "use_fabric", True, force_add=True)
        OmegaConf.update(cfg.sim, "device", "cpu", force_add=True)
        env = create(cfg, app, **kwargs)
        try:
            if not stop.is_set():
                reset_studio_scene(env)
                stream_scene(env, stream, commands, stop)
        finally:
            stop.set()
            env.close()
        raise Finished

    entry.create_eval_env = run
    try:
        entry.main()
    except Finished:
        pass
    except Exception:
        # Kit can exit the interpreter during close(), before Python reports the error.
        import traceback

        traceback.print_exc()
        raise
    finally:
        entry.simulation_app.close()


if __name__ == "__main__":
    main()
