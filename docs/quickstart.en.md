# Tron2 GUI

Explore a DACH_TRON2A arm in a local Viser workspace. Start on a desktop with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Use Python 3.12. The OMPL wheel for Apple Silicon requires macOS 15 or later.

```bash
git clone https://github.com/bcTiann/tron2-gui.git
cd tron2-gui
uv run --locked tron2-gui
```

The browser opens [localhost](http://127.0.0.1:8767/). On first launch the app downloads a pinned [robot model](../NOTICE.md) and verifies its files. After dependency setup, use `--model-dir /path/to/DACH_TRON2A` for an existing copy or `--port 8768` for a different port. The default session is offline.

- Select an arm and drag the yellow target. The blue preview shows an IK solution. Scan a point, XY plane or XYZ volume at the selected orientation.
- A checks joint limits. B adds endpoint collision checks. C searches for a path from the current start. A green point under B can still fail C.
- Inspect the planned path and duration. Use **Target → Joint angles** to edit J1–J7. To run the original pendant separately, use `uv run --locked tron2-classic --offline`.

## Optional sources

Offline planning, the hardware connection and standard Isaac Lab simulation do not require a controller update archive. Hardware uses the controller already on the robot. The simulator uses the included PD and gripper models. External MoveP and MoveL previews require compatible libraries.

![Connections to TRON2A hardware or Isaac Lab](connections.svg)

For a read-only robot session, set the two variables to the controller address and full device ID, then select **Connect robot** in the UI.

```bash
uv run --locked tron2-gui --studio-sources --read-only \
  --robot-host "$ROBOT_HOST" --robot-id "$ROBOT_ID"
```

For simulation only, prepare the [Linux GPU host and current overlay](../integrations/robodojo/README.md), then replace the SSH destination and remote path below. Select **Connect Isaac Lab**. The GUI sends the default head and wrist pinhole cameras to the worker. No device ID or calibration files are needed.

```bash
uv run --locked --extra camera tron2-gui --studio-sources \
  --isaac-host user@gpu-box --isaac-root /srv/RoboDojo-TRON2 --isaac-task stack_bowls
```

Hardware motion and mixed robot/simulation sessions require a compatible calibration bundle and its referenced files. Device-specific calibrations are not distributed with the project. The [source guide](studio-sources.md) covers calibrated RGB-D, top views and profiles. [Isaac Lab](isaac.md) requires a separate Linux simulation environment, assets and SSH access. Its default gripper model takes opening, speed and force settings and runs without firmware.

**Hardware motion is opt-in.** With motion enabled, some controls send commands immediately. The planner permits up to 6 cm of vertical finger overlap with the modeled table. Physical contact forces are unknown. Live point clouds, loose objects and payloads are outside automatic collision checking. Verify the scene, paths and emergency stop before operating hardware.

Use a separate environment from the original Pose Studio. The Python import namespace is shared.
