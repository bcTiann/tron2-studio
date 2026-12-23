"""Tron2 GUI · Local DACH TRON2A workspace and teach pendant."""

import argparse
import os
import re
import signal
import sys
from pathlib import Path

from . import assets
from .station import ISAAC_TASKS

SIDES = ("left", "right")


def load_visual_urdf(assembly: Path, vendor: Path, *, reach=False):
    """Use measured joint frames, filling missing body meshes and fitting the OEM claws."""
    import xml.etree.ElementTree as ET
    from copy import deepcopy
    from io import BytesIO

    import yourdfpy

    def branch(tree, mount):
        joints = tree.findall("joint")
        root = tree.find(f"joint[@name='{mount}']")
        if root is None:
            raise ValueError(f"URDF 缺少夹爪安装关节 {mount}")
        selected = {root}
        links = {root.find("child").attrib["link"]}
        for _ in joints:
            downstream = {joint for joint in joints if joint.find("parent").attrib["link"] in links}
            if downstream <= selected:
                break
            selected.update(downstream)
            links.update(joint.find("child").attrib["link"] for joint in downstream)
        return [
            node for node in tree if node in selected or (node.tag == "link" and node.get("name") in links)
        ]

    assembly, vendor = assembly.resolve(strict=True), vendor.resolve(strict=True)
    model, native = ET.parse(assembly).getroot(), ET.parse(vendor).getroot()
    world_to_base = model.find("joint[@name='world_to_base']")
    if world_to_base is not None:
        model.remove(world_to_base)
        model.remove(model.find("link[@name='world']"))
    for side in SIDES if assembly != vendor else ():
        for part in branch(model, f"{side}_adapter_mount"):
            model.remove(part)
        for part in branch(native, f"grasper_base_{side[0].upper()}_Joint"):
            model.append(deepcopy(part))

    assets = vendor.parent.parent / "meshes"
    for link in model.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            name = Path(mesh.attrib["filename"])
            if reach and name.name.startswith("wrist_roll_") and name.name.endswith("_Link_cam.STL"):
                name = Path(name.name.replace("_cam.STL", ".STL"))
            if (
                reach
                and name.parts[:2] in {("meshes", "cameras"), ("meshes", "wrist_camera_brackets")}
                and "wrist" in link.get("name", "")
            ):
                link.remove(visual)
                continue
            local, fallback = assembly.parent / name, assets / name.name
            if assembly != vendor and local.is_file():
                mesh.set("filename", str(local))
            elif fallback.is_file():
                mesh.set("filename", str(fallback))
            elif name.parts[:2] in {("meshes", "cameras"), ("meshes", "wrist_camera_brackets")}:
                link.remove(visual)  # Retain the calibrated camera and optical frames.
            else:
                raise FileNotFoundError(f"{link.get('name')} 缺少网格：{name}")
    return yourdfpy.URDF.load(
        BytesIO(ET.tostring(model, encoding="utf-8")),
        filename_handler=yourdfpy.filename_handler_null,
        load_collision_meshes=False,
        build_collision_scene_graph=False,
    )


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--read-only", action="store_true", help="Read joint, TCP and gripper feedback only (default)"
    )
    modes.add_argument("--enable-motion", action="store_true", help="Enable confirmed hardware motion")
    modes.add_argument("--offline", action="store_true", help="Inspect targets without an SDK connection")
    modes.add_argument(
        "--fetch-model", action="store_true", help="Download, verify and cache the model, then exit"
    )
    parser.add_argument(
        "--reach",
        action="store_true",
        help="Reach and Plan workspace (requires --offline or explicit --read-only)",
    )
    parser.add_argument(
        "--reach-snapshot", type=Path, help="Replay a local controller feedback record in offline Reach"
    )
    parser.add_argument("--studio", action="store_true", help="Tron2 GUI workspace and teach pendant")
    parser.add_argument(
        "--presets-without-table",
        action="store_true",
        help="Table-free test rig: omit the virtual table for fixed arm presets only",
    )
    vision = parser.add_mutually_exclusive_group()
    vision.add_argument("--rgbd-snapshot", type=Path, help="Calibrated Cap-X snapshot for offline Tron2 GUI")
    vision.add_argument("--rgbd-profile", type=Path, help="Cap-X read-only ROS camera profile for Tron2 GUI")
    vision.add_argument("--isaac-host", help="SSH host for the isolated RoboDojo simulation")
    parser.add_argument("--isaac-root", help="Absolute RoboDojo-TRON2 path on the SSH host")
    parser.add_argument(
        "--isaac-task", choices=ISAAC_TASKS, help="RoboDojo scene for Isaac Lab (default: stack_blocks)"
    )
    parser.add_argument("--reach-cache", type=Path, default=Path("output/reach"))
    parser.add_argument("--port", type=int, default=8767, help="Local UI port")
    parser.add_argument("--robot-host", help="TRON2 controller IPv4 address or hostname")
    parser.add_argument("--robot-port", type=int, default=5000, help="Controller SDK WebSocket port")
    parser.add_argument("--robot-id", help="Your controller's DACH_TRON2A_... accid")
    parser.add_argument("--model-dir", type=Path, help="Existing verified DACH_TRON2A directory")
    parser.add_argument(
        "--calibration-root", type=Path, help="Directory containing sp_vision/configs calibration data"
    )
    parser.add_argument("--bundle", type=Path, help="Matching calibration_bundle.json")
    parser.add_argument("--camera-host", help="SSH [user@]host for synchronized ROS 2 head capture")
    parser.add_argument("--initial-preview", type=Path, help="Single pose JSON with robot_accid")
    parser.add_argument("--preset-file", type=Path, help="Override the per-device preset file")
    parser.add_argument("--no-browser", action="store_true", help="Print URL without opening a browser")
    parser.add_argument(
        "--studio-sources",
        action="store_true",
        help="Switchable sources. Starts disconnected, never contacts hardware on launch.",
    )
    parser.add_argument("--planner-host", help="Optional SSH host for offline MoveP / MoveL")
    parser.add_argument("--planner-root", help="Absolute RoboDojo root for the offline planner")
    args = parser.parse_args(argv)
    if args.planner_host or args.planner_root:
        if not (args.studio and args.planner_host and args.planner_root
                and re.fullmatch(r"(?:[\w.]+@)?[\w][\w.-]*", args.planner_host)
                and args.planner_root.startswith("/")):
            parser.error("Use --studio with --planner-host and absolute --planner-root together")
    if args.studio_sources:
        if not args.studio or args.rgbd_profile or args.rgbd_snapshot:
            parser.error("--studio-sources requires Tron2 GUI without a replay or live profile")
        if args.robot_host or args.camera_host:
            if not (args.robot_host and args.robot_id and (args.enable_motion or args.read_only)):
                parser.error("Robot source requires host, ID and explicit SDK mode")
        elif not args.offline:
            parser.error("Use --offline without a robot source")
    if any(x is not None for x in (args.isaac_host, args.isaac_root, args.isaac_task)):
        args.isaac_task = args.isaac_task or "stack_blocks"
        virtual = args.offline and not any((args.robot_host, args.camera_host, args.bundle, args.calibration_root))
        if not (
            args.isaac_host
            and args.isaac_root
            and args.studio
            and (args.studio_sources or (args.offline and not args.robot_host))
            and not args.reach_snapshot
            and (virtual or (args.bundle and args.calibration_root and args.robot_id))
            and args.isaac_root.startswith("/")
            and re.fullmatch(r"(?:[\w.]+@)?[\w][\w.-]*", args.isaac_host)
        ):
            parser.error(
                "Isaac needs --studio, --offline or --studio-sources, SSH host, absolute root. "
                "For hardware or custom calibration provide ID, bundle and calibration root."
            )
        try:
            import cv2  # noqa: F401
        except ImportError:
            parser.error("Isaac requires --extra camera")
    if (args.rgbd_snapshot or args.rgbd_profile) and (
        not args.studio
        or not args.bundle
        or (args.rgbd_snapshot and not args.offline)
        or (args.rgbd_profile and not args.read_only)
    ):
        parser.error(
            "RGB-D requires calibrated --studio with --offline for recordings or --read-only for streams"
        )
    if args.studio:
        if args.initial_preview or (args.camera_host and not args.studio_sources) or args.fetch_model:
            parser.error("--studio does not accept preview files, camera hosts or model downloads")
        if not args.offline and not (
            (args.read_only or args.enable_motion) and args.robot_host and args.robot_id
        ):
            parser.error("--studio requires --offline or explicit mode, controller host and ID")
        if args.enable_motion and not args.bundle:
            parser.error("Tron2 GUI motion requires matching local calibration")
        args.reach = True
    if (
        args.reach
        and not args.offline
        and not args.studio
        and not (args.read_only and args.robot_host and args.robot_id and not args.camera_host)
    ):
        parser.error("--reach requires --offline, or --read-only with explicit --robot-host and --robot-id")
    if args.reach_snapshot and not (args.reach and args.offline and args.robot_id):
        parser.error("--reach-snapshot requires --reach --offline --robot-id")
    args.record = None
    if args.reach_snapshot:
        from .reach.feedback import load_snapshot

        try:
            args.record = load_snapshot(args.reach_snapshot, args.robot_id)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            parser.error(f"Invalid feedback snapshot: {exc}")
    if not 1 <= args.port <= 65535 or not 1 <= args.robot_port <= 65535:
        parser.error("Ports must be in 1..65535.")
    if args.fetch_model:
        if args.model_dir:
            parser.error("--fetch-model installs to the default cache. Use --model-dir for existing models.")
        return args
    args.read_only = not args.enable_motion
    args.connect = not args.offline and not args.reach
    if args.offline:
        if args.camera_host or args.robot_host:
            parser.error("--offline cannot use a hardware host.")
        args.robot_id = args.robot_id or "offline"
    else:
        args.robot_host = args.robot_host or os.environ.get("TRON2_ROBOT_HOST")
        args.robot_id = args.robot_id or os.environ.get("TRON2_ROBOT_ID")
        if sys.stdin.isatty():
            args.robot_host = args.robot_host or input("控制器 IP / Controller IP: ").strip()
            args.robot_id = args.robot_id or input("设备编号 / Controller accid (DACH_TRON2A_...): ").strip()
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", args.robot_host or ""):
            parser.error("Provide --robot-host with the SDK controller's IP or hostname.")
    if not (args.offline and args.robot_id == "offline") and not re.fullmatch(
        r"DACH_TRON2A_[A-Za-z0-9_-]+", args.robot_id or ""
    ):
        parser.error("Provide --robot-id DACH_TRON2A_... matching this controller.")
    if bool(args.calibration_root) != bool(args.bundle):
        parser.error("Use --calibration-root and --bundle together.")
    if args.camera_host and (
        not args.bundle or not re.fullmatch(r"(?:[\w.]+@)?[\w][\w.-]*", args.camera_host)
    ):
        parser.error("--camera-host needs [user@]host and the device calibration options.")
    default_file = Path.home() / ".config" / "tron2-pose-studio" / f"{args.robot_id}.json"
    args.preset_file = (args.preset_file or default_file).expanduser()
    return args


def models(args):
    from types import SimpleNamespace

    from .calibration import Tron2Calibration

    directory = args.model_dir.expanduser() if args.model_dir else assets.CACHE
    print(f"Verifying DACH_TRON2A model · {directory}", flush=True)
    vendor, args.collision_xml = assets.full_model(directory, fetch=args.model_dir is None)
    assembly = vendor
    calibration = SimpleNamespace(base_link="base_Link", provenance={"urdf": {"path": str(vendor)}})
    camera = None
    if args.bundle:
        root = args.calibration_root.expanduser().resolve(strict=True)
        calibration = Tron2Calibration(args.bundle, root)
        if calibration.provenance["robot_accid"] != args.robot_id or calibration.base_link != "base_Link":
            raise ValueError("Calibration robot ID or base frame does not match.")
        assembly = Path(calibration.provenance["urdf"]["path"])
        if args.camera_host and not getattr(args, "studio_sources", False):
            camera = root / "sp_vision/configs/head_config.json"
    elif getattr(args, "isaac_host", None) and args.offline:
        from .sim_camera import SimulationRig

        calibration = SimulationRig(vendor)
        print("Isaac Lab · virtual RGB-D cameras · 640×480", flush=True)
    return calibration, load_visual_urdf(assembly, vendor, reach=getattr(args, "reach", False)), camera


def studio_main():
    """Launch the workspace offline unless the operator chooses an SDK mode."""
    argv = sys.argv[1:]
    if not any(flag in argv for flag in ("--fetch-model", "--reach", "--studio")):
        argv = ["--studio", *argv]
    if not any(flag in argv for flag in ("--fetch-model", "--offline", "--read-only", "--enable-motion")):
        argv = ["--offline", *argv]
    return main(argv)


def main(argv=None):
    args = parse_options(argv)
    try:
        if args.fetch_model:
            assets.full_model(assets.CACHE, fetch=True)
            print(f"Verified {assets.CACHE}")
            return
        calibration, urdf, camera = models(args)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        raise SystemExit(f"TRON2 setup failed: {exc}") from exc

    import viser

    server = viser.ViserServer(
        host="127.0.0.1", port=args.port, label="Tron2 GUI" if args.studio else "Tron2 GUI · Classic"
    )
    studio = None
    try:
        if server.get_port() != args.port:
            raise SystemExit(f"Port {args.port} busy. Set --port to another local port.")
        if args.studio:
            from .station.app import Station

            studio = Station(server, args, calibration, urdf)
        else:
            from .studio import Studio

            studio = Studio(server, args, calibration, urdf, camera)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: studio.stop.set())
        studio.start()
        url = f"http://127.0.0.1:{server.get_port()}/"
        mode = "OFFLINE" if args.offline else "READ ONLY" if args.read_only else "HARDWARE CONTROL"
        print(f"{args.robot_id} · {mode} · {url}", flush=True)
        if not args.no_browser:
            import webbrowser

            webbrowser.open(url)
        studio.stop.wait()
    finally:
        if studio is not None:
            studio.close()
        server.stop()


if __name__ == "__main__":
    main()
