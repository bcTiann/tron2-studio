# Tron2 GUI

**在同一个浏览器工作空间里，为 TRON2A 双臂选取抓取点、检查可达性、规划路径，并连接真机或 Isaac Lab 执行。**

A community GUI for LimX DACH_TRON2A. Plan offline, connect to a physical robot, or run RoboDojo tasks in Isaac Lab. [English quick start](docs/quickstart.en.md) · [操作手册](docs/studio.md) · [真机接入](docs/studio-sources.md) · [Isaac Lab](docs/isaac.md)

![Tron2 GUI 离线工作空间，黄色夹爪是目标，蓝色手臂是逆解预览，右侧可编辑目标位姿](docs/studio.png)

## 第一次使用

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git。推荐 Python 3.12。Apple Silicon 上建议使用 macOS 15 或更高版本以匹配 OMPL。

```bash
git clone https://github.com/bcTiann/tron2-gui.git
cd tron2-gui
uv run --locked tron2-gui
```

浏览器会打开 [本地工作空间](http://127.0.0.1:8767/)。默认离线，首次运行自动下载并校验[机器人模型](NOTICE.md)。端口占用时加 `--port 8768`。也可以先运行 `uv run --locked tron2-gui --fetch-model`，复制打印出的模型目录，在另一台已装好依赖的机器上用 `--model-dir /path/to/DACH_TRON2A` 指定它。

**需要单独下载 TRON2 主控升级包吗？** 下表四种常用方式都不用。真机使用机器人上已安装的控制器，默认仿真使用仓库提供的驱动。只有选用[外部运动规划库或特定控制器后端](integrations/robodojo/README.md#planner)时，才需要另行提供相应运行库或后端。

| 我想做什么 | 还要准备什么 |
| --- | --- |
| 离线规划、扫描可达空间 | 只需上述安装，初次下载需要网络 |
| 读取真机关节和夹爪反馈 | 可达的主控地址、完整设备编号，使用只读模式 |
| 真机运动、三路 RGB-D 与点云 | 运动需要匹配的标定目录和标定包。相机还需要 camera 依赖和相机电脑 SSH 权限 |
| 接入 Isaac Lab 仿真 | Linux GPU 主机、SSH、RoboDojo 环境与资产、camera 依赖。自带三路虚拟相机，无需真机或标定包 |

![Tron2 GUI 的真机和仿真数据流，控制指令发给选中的来源，关节反馈与三路 RGB-D 返回工作空间](docs/connections.svg)

## 连接真机

先在同一网络中读取反馈。将两个变量改成设备实际值，主控端口默认是 5000。

```bash
export ROBOT_HOST=robot.local
export ROBOT_ID=DACH_TRON2A_EXAMPLE
uv run --locked tron2-gui --studio-sources --read-only \
  --robot-host "$ROBOT_HOST" --robot-id "$ROBOT_ID"
```

在顶栏选择 **连接真机 / Connect robot**。此命令只读，不需要相机电脑。要看头部和左右腕画面、点云及指尖剖面，请按[标定与完整启动命令](docs/studio-sources.md#runtime)接入相机。在 High Level Dev 下显式启用 `--enable-motion` 后，可操作夹爪、头部、双臂预设和路径执行。直连段使用 MoveJ，多路点绕行使用 ServoJ。

> **执行前请核对顶栏来源和实际环境。** 真机控制模式下，夹爪、头部和预设可以直接下发。点云中的物体、手持物不会自动成为规划障碍。模型允许夹指与桌面沿竖直方向最多重叠 6 cm，这个几何容差不表示真实夹指可压缩的距离。

## 连接 Isaac Lab

先在仿真主机按 [RoboDojo 安装说明](integrations/robodojo/README.md)配置运行环境、导入机器人模型并准备任务资产。已有环境请更新远端 overlay。桌面端将示例主机名和路径换成自己的，运行以下命令。

```bash
uv run --locked --extra camera tron2-gui --studio-sources \
  --isaac-host user@gpu-box --isaac-root /srv/RoboDojo-TRON2 --isaac-task stack_bowls
```

在顶栏选择 **连接仿真 / Connect Isaac Lab**。纯仿真自动使用头部和左右腕虚拟 RGB-D 相机，无需设备编号、主控包或相机标定文件。使用实测参数或同时配置真机时见[仿真相机说明](docs/isaac.md)。

- 可切换叠碗、叠积木、挂杯子、推 T 形块、装箱和插试管，支持换布局与重置。
- 默认手臂驱动使用显式 PD 与重力补偿，夹爪支持开度、速度和力度。接触和滑动由 PhysX 求解，不需要夹爪固件。
- 配置两种来源后，可以在同一页面切换。黄色目标夹爪保留，规划起点、相机画面和点云改用新来源。只切换来源不会发出运动指令。

## 如何看懂可达点

拖动黄色目标夹爪或调整右侧六自由度，观察蓝色手臂的逆解预览。**绿色点的含义取决于判定条件**。A 检查关节限位，B 再检查终点碰撞，C 还要从当前起点找到路径。B 通过的点仍可能找不到路径。

如果抓取位置固定、手腕方向可以调整，打开 **偏航 / Yaw**。保持俯仰和横滚，每隔 15° 检查一个方向。点选色块或球体，查看 24 个方向中哪些有可用终点、哪些能直连或需要绕行。

![偏航扫描示例，色块表示不同位置可用的偏航角数量](docs/yaw.png)

更多操作见[工作空间手册](docs/studio.md)、[限位对比](docs/reach.md)和[经典示教器](docs/hardware.md)。

## 开发

```bash
uv sync --locked --extra camera
.venv/bin/tron2-gui --fetch-model
.venv/bin/python -m unittest discover -s tests
node --test tests/*.cjs
(cd integrations/robodojo/overlay && ../../../.venv/bin/python -m unittest discover -s tests)
uv build
```

从 [TRON2 Pose Studio](https://github.com/bcTiann/tron2-pose-studio) 升级时，请使用独立虚拟环境。保留了 `tron2_pose_studio` Python 导入名和旧模型缓存位置。

独立社区项目。源代码采用 [MIT 许可](LICENSE)。机器人模型、仿真资产和外部运行库各自遵循上游条款，见 [NOTICE](NOTICE.md)。
