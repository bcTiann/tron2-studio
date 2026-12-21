# TRON2 Studio

Explore a DACH_TRON2A arm in a local Viser workspace. Start on a desktop with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Use Python 3.12. The OMPL wheel for Apple Silicon requires macOS 15 or later.

```bash
git clone https://github.com/bcTiann/tron2-studio.git
cd tron2-studio
uv run --locked tron2-studio
```

The browser opens [localhost](http://127.0.0.1:8767/). On first launch the app downloads a pinned [robot model](../NOTICE.md) and verifies its files. After dependency setup, use `--model-dir /path/to/DACH_TRON2A` for an existing copy or `--port 8768` for a different port. The default session is offline.

- Select an arm and drag the yellow target. The blue preview shows an IK solution. Scan a point, XY plane or XYZ volume at the selected orientation.
- A checks joint limits. B adds endpoint collision checks. C searches for a path from the current start. A green point under B can still fail C.
- Press **Play** to preview. Use **Teach** to inspect joint angles. To run the original pendant separately, use `uv run --locked tron2-classic --offline`.

## Optional sources

For a read-only robot session, set the two variables to the controller address and full device ID, then select **Connect robot** in the UI.

```bash
uv run --locked tron2-studio --studio-sources --read-only \
  --robot-host "$ROBOT_HOST" --robot-id "$ROBOT_ID"
```

The [source guide](studio-sources.md) covers calibrated RGB-D, top views and profiles. [Isaac integration](../integrations/robodojo/README.md) requires a separate Linux simulation environment, assets and calibration. Its default gripper model takes opening, speed and force settings and runs without firmware.

**Hardware motion is opt-in.** With motion enabled, some controls send commands immediately. The planner permits up to 6 cm of vertical finger overlap with the modeled table. Physical contact forces are unknown. Live point clouds, loose objects and payloads are outside automatic collision checking. Verify the scene, paths and emergency stop before operating hardware.

Use a separate environment from the original Pose Studio. The Python import namespace is shared.
