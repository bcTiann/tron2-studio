# TRON2 Studio

**从一个抓取点开始，检查双臂能否够到、沿什么路径到达，再播放和调整轨迹。** 适用于 LimX DACH_TRON2A 的本地浏览器工作台，提供中英双语界面。

A local workspace for TRON2A reachability, motion planning, teaching and RGB-D inspection. [English quick start](docs/quickstart.en.md) · [操作手册](docs/studio.md) · [连接真机](docs/studio-sources.md) · [Isaac Lab](docs/isaac.md)

![离线工作空间中的黄色目标夹爪、蓝色逆解和绿色可达点](docs/studio.png)

## 第一次运行

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git。推荐 Python 3.12，项目已固定 Python 小版本。Apple Silicon 请使用 macOS 15 或更高版本以匹配 OMPL 运行环境。

```bash
git clone https://github.com/bcTiann/tron2-studio.git
cd tron2-studio
uv run --locked tron2-studio
```

浏览器会打开 [本地工作空间](http://127.0.0.1:8767/)。默认离线，首次运行会下载并校验[机器人模型](NOTICE.md)。不需要真机、Isaac 或固件。端口占用时加 `--port 8768`。无网络环境可提前运行 `uv run --locked tron2-studio --fetch-model`，把打印出的目录整体复制到目标机，安装依赖后加 `--model-dir /path/to/DACH_TRON2A` 启动。

1. 在「工作空间」选一只手臂，拖动黄色夹爪或修改右侧目标位姿。蓝色手臂显示候选逆解。
2. 选择「单点」「平面」或「空间」。A 检查关节限位，B 再检查终点碰撞，C 从当前起点搜索路径。绿色点的含义随当前检查条件变化。
3. 看到「已找到路径」后按「播放」。动一动目标或切换候选解，比较直连和绕行。预览不会向真机发送动作。

## 选择运行环境

| 需求 | 入口 | 需要准备 |
| --- | --- | --- |
| 工作空间、轨迹和关节示教 | [离线手册](docs/studio.md) | 上面的默认安装 |
| 头部与双腕 RGB-D、点云、俯视和剖面 | [统一看板](docs/studio-sources.md) | `--extra camera`、标定、相机数据源 |
| 真机反馈与控制 | [SDK 接入](docs/studio-sources.md#runtime) | 控制器地址、设备编号。运动需匹配的标定和显式启用 |
| 仿真任务、抓取与重置 | [Isaac Lab 与 RoboDojo](docs/isaac.md) | 远端仿真环境、机器人和任务资产、标定。默认采用独立夹爪模型 |
| MoveP / MoveL 离线预览 | [可选规划桥](integrations/robodojo/README.md#planner) | 自备兼容运动库及运行环境 |
| 经典示教器与限位对比 | [经典版](docs/hardware.md) · [Reach](docs/reach.md) | `tron2-classic --offline` 或 `tron2-studio --reach` |

**使用真机前请核对现场和模型。** 规划器允许夹指与建模桌面沿竖直方向最多重叠 6 cm。这个数是几何容差，不能推算夹指可压缩量或接触力。点云、桌面物体和手持物不会自动加入碰撞模型。真机控制模式下，关节直达、预设和夹爪操作可能立即下发。请先用只读模式核对反馈，保持现场急停可用。

## 开发

```bash
uv sync --locked --extra camera
.venv/bin/tron2-studio --fetch-model
.venv/bin/python -m unittest discover -s tests
node --test tests/*.cjs
(cd integrations/robodojo/overlay && ../../../.venv/bin/python -m unittest discover -s tests)
uv build
```

从 [TRON2 Pose Studio](https://github.com/bcTiann/tron2-pose-studio) 升级时，请使用独立虚拟环境。保留了 `tron2_pose_studio` Python 导入名和旧模型缓存位置。

独立社区项目。源代码采用 [MIT 许可](LICENSE)。机器人模型、仿真资产和外部运行库各自遵循上游条款，见 [NOTICE](NOTICE.md)。
