# TRON2A for RoboDojo and Isaac Lab

This optional overlay targets [RoboDojo a2bf7a7](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13) and its XPolicyLab submodule. It provides a TRON2A articulation, a dual-arm position reference driver with explicit PD and gravity compensation, an independent [gripper model](overlay/env/robot_manager/robot_config/TRON2-grippers.md), calibrated camera mounts and six task layouts. See the [upstream license](LICENSE).

The desktop install runs independently. For the simulator, prepare a Linux host with NVIDIA graphics, Isaac Sim 5.x, a matching Isaac Lab environment, RoboDojo task assets and the required saved layouts. Use separate clean directories for the following steps.

## Install the overlay

Run from a checkout of Tron2 GUI on the simulation host. Follow RoboDojo's setup instructions at the linked revision for its Python dependencies, submodules and assets.

```bash
integration="$PWD/integrations/robodojo"
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git ../RoboDojo-TRON2
cd ../RoboDojo-TRON2
git checkout --detach a2bf7a7e640eea2d9df9e8d8b967c809d079ad13
git submodule update --init --recursive
git apply --check "$integration/changes.patch" && git apply "$integration/changes.patch"
cp -R "$integration/overlay/." .
python -m unittest discover -s tests -p test_tron2_grip_model.py
```

## Prepare the robot

Use the [simulation asset revision](https://github.com/limxdynamics/tron2-robot-description/tree/6c01fc07eb0d004bc9c79a3466bb0542fbe0daf7) below. The offline viewer cache targets a different revision. From the RoboDojo root, with the Isaac Python environment active, use a fresh asset directory for conversion.

```bash
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-description
git -C ../tron2-description checkout --detach 6c01fc07eb0d004bc9c79a3466bb0542fbe0daf7
mkdir -p Assets/Robots/tron2/tron2a
cp -R ../tron2-description/tron2a/DACH_TRON2A Assets/Robots/tron2/tron2a/
CUDA_VISIBLE_DEVICES=0 python Assets/Robots/tron2/convert.py
```

The converter verifies the mesh identifiers, imports the URDF, adjusts mimic joints and writes `Assets/Robots/tron2/usd/TRON2.usd` with its configuration layers. Keep the original URDF alongside it. Select an available GPU. The conversion depends on the Isaac importer and prim layout. To check gripping with a pre-positioned block, run `python -m scripts.check_tron2_grip` in the configured environment.

**Simulation only with Tron2 GUI:** skip the calibration file. The [desktop launcher](../../docs/isaac.md) passes three virtual camera profiles in the process environment for each launch. For an existing installation, update `env/robot_manager/robot_class/tron2.py` from this overlay before starting. This does not change any existing calibration on disk.

**Standalone RoboDojo with virtual cameras:** on the desktop, run the following from the Tron2 GUI checkout. Copy the generated JSON to the simulation host. In the shell launching RoboDojo, run `export TRON2_GUI_SIM_CAMERAS="$(cat virtual-cameras.json)"`. Unset this variable to restore file-based calibration. This step is unnecessary when launching from the GUI.

```bash
uv run --locked python -m tron2_pose_studio.sim_camera > virtual-cameras.json
```

**Measured camera mode:** supply `Assets/Robots/tron2/calibration.json`. Copy only the `cameras` object from your matching Tron2 GUI bundle inside a JSON object with the same key. The entries `head`, `left_wrist` and `right_wrist` each need `parent_link`, `T_parent_camera_cv` (4×4 optical-to-parent transform in metres), `image_size`, `camera_matrix` and `distortion`. See [camera loading](overlay/env/robot_manager/robot_class/tron2.py). Keep calibration files local.

## Run with Tron2 GUI

The [SSH launcher](../../src/tron2_pose_studio/station/isaac.sh) expects a sibling `../dojo-runtime` directory. Copy [demo.yml](demo.yml) there. Create a writable `tmp` subdirectory. Supply `activate.sh` that activates the working simulation Python environment, exports `D` as the absolute path of this runtime directory and returns without starting the sim. For example, adapt this to your host.

```bash
export D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$D/env/bin/activate"
export TRON2_ARM_BACKEND=position
export TRON2_GRIPPER_BACKEND=model
```

The launcher imports `client_server.ws.model_server` from XPolicyLab. To isolate the server's WebSocket dependency, install `websockets==15.0.1` into `$D/ws`. Check SSH key access, `nvidia-smi`, `flock`, camera rendering, and the upstream demo environment before using [Tron2 GUI sources](../../docs/isaac.md). The launcher receives its worker script over SSH from the local Tron2 GUI process. Task resets change the simulation state.

The defaults need no controller firmware. The optional `limx` arm and `firmware` gripper selectors require separately installed backends. Neither the position driver nor the gripper approximation guarantees controller-equivalent dynamics.

<a id="planner"></a>

## Optional MoveP and MoveL preview

The desktop can request a plan from a separate host via `--planner-host HOST --planner-root /absolute/path/to/RoboDojo-TRON2`. The root must provide `env/robot_manager/tron2_arm/movep.sh`. [movep.cpp](overlay/env/robot_manager/tron2_arm/movep.cpp) uses the motion headers and external motion, kinematics and trajectory libraries. The included build and launch scripts illustrate an ARM64 layout with an external compiler, libraries, model and runner. Supply a compatible installation or adapt the scripts to your own SDK layout. Ordinary IK, OMPL planning and gripper simulation do not use this service.
