# TRON2 Studio development

Use the repository's Python 3.12 environment. See [README](README.md) for the offline smoke test, Python and Node suites, gripper regression and build. The default Studio command runs without a robot. Keep device operations separate from tests.

- `src/tron2_pose_studio/station` contains the browser workspace and source adapters. `reach` contains planning and collision code.
- Use the shared gripper definition in `integrations/robodojo/overlay` for simulation changes. Keep hardware SDK commands independent of the simulator.
- Preserve the existing import namespace. Keep English and Chinese controls consistent.
- Keep device identifiers, local profiles, calibration, captures, proprietary binaries and controller research outside this repository. Build from a clean tree and inspect the source archive as well as the wheel.
