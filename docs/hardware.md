# 经典示教器 · 真机接入与验收

本文对应旧版入口 `tron2-classic`。当前统一看板请使用[数据源与操作指南](studio-sources.md)。

## 首次连接

本工具使用控制器的 WebSocket 接口，默认端口 5000。控制器地址与相机主机可以不同。默认只读。控制模式需要显式传入 `--enable-motion`。有多台机器人时，每次核对界面上的设备编号、IP 和真机。设备编号取自启动参数，不能单靠显示的编号验证目标设备身份。

已知配置时可用以下命令替代交互输入。将大写占位内容替换为你自己的配置。

```bash
uv run --locked tron2-classic --robot-host CONTROLLER_HOST --robot-id DACH_TRON2A_XXX --read-only
```

- **读不到反馈**。确认电脑到控制器的网络、控制器运行状态、accid、端口和协议。控制器需要提供 `request_get_joint_state`、`request_get_move_pose`、`request_get_limx_2fclaw_state`。实测姿态以真实反馈为准，TCP 反馈的更新频率低于关节反馈。
- **端口冲突**。用 `--port 8768` 改本地页面端口。用 `--robot-port` 改设备端口。
- **无法访问 GitHub**。在有网络的电脑运行 `uv run --locked tron2-classic --fetch-model`，复制命令打印的完整缓存目录。目标机用 `--model-dir /path/to/DACH_TRON2A` 指向含 urdf、xml、meshes 的这一层。程序使用 SHA-256 验证固定版本。Python 依赖也需提前安装。
- **只检查姿态文件**。已缓存模型后使用 `--offline --robot-id DACH_TRON2A_XXX`，不会建立 SDK 连接。可传 `--initial-preview` 载入包含 robot_accid、q_rad 和 gripper_percent 的单姿态 JSON。q_rad 的 16 个值依次是左臂 7、右臂 7、头部俯仰和偏航，开度为左右两个百分数。
- **更换末端或机型**。标准 SDK TCP 在腕部末轴坐标系中的偏移为 (−0.0338, 0, −0.2125) m。更换工具、改变安装或机型后，应重新核对 TCP、限位、夹爪联动和碰撞模型。本版没有其他机型配置。

## 下发前检查

1. 由熟悉该机器人的操作者对照厂商文档检查工作区、控制模式、急停和其他控制进程。在可信独占的电脑上运行。工作台、线缆、人员和外接工具不在模型检查范围内。
2. 先只读核对关节顺序、角度单位、夹爪开度与左右 TCP。蓝色对齐真机后，检查末端是否对应，若有异常停止验证。
3. 重新以 `--enable-motion` 启动。先在已确认净空的范围内验证单一部位和小范围变更。核对弹窗的设备编号、关节、时长和目标，再确认。确认窗口 45 秒过期，状态变化时需重新核对。请观察实际反馈，模型可解不代表运动路径可用。
4. 打开确认窗口前会预检整条 MoveJ 路径。执行时，每段 MoveJ 下发前会用最新反馈再次检查。程序按原厂几何对关节插值进行离散自碰撞检查。它不覆盖全部连续运动、环境、头部或夹爪独立动作。时长由用户选择，程序不证明速度、力矩或负载合适。Prepare 和停车可能经过侧向展开，需检查两侧空间。反馈异常时停止后续操作。

## 中途停止后续段

执行期间，右侧顶部的红色「停止后续段」会取消尚未发送的指令。已经发出或正在传输的指令仍可能执行。请观察当前段的实际反馈，等待动作结束。该按钮没有硬件急停功能。

最后一个浏览器页面关闭或刷新导致连接数归零时，程序会断开 SDK 并取消剩余段。重新打开后手动连接，核对实际姿态再重新确认。遇到异常按现场急停规程处理。

## 可选的头相机 TCP 投影

使用自己设备的 [TRON2 相机标定工具](https://github.com/zengxiong111/tron2_camera_calibration) 工作目录。需要有同一台机器人的三相机标定导出包、原始内外参文件、`sp_vision/configs/` 中的 head、wrist_left、wrist 配置和对应 assembly URDF，且三者指向同一份机器人模型。标定读取只解析 JSON 和 URDF，关节正解由本包通过 yourdfpy 计算，无需安装外部标定仓库的 Python 模块。请勿使用其他设备的标定值。

在相机主机配置 ROS 2 彩色压缩图像与关节反馈，确认相机主机提供 rclpy 和 sensor_msgs，先核实 SSH 主机密钥并配置公钥登录。点击采集时，本程序通过 SSH 将随包提供的 ros_snapshot.py 送入远端 Python 标准输入，临时订阅话题，取得一帧后退出。默认订阅 `/camera/top/color/image_raw/compressed` 和 `/joint_states`，可在 head_config.json 的 capture 字段中设置 color_topic、joint_topic、ros_setup 和 ros_domain_id。以下参数为占位示例。

```bash
uv run --locked --extra camera tron2-classic \
  --robot-host CONTROLLER_HOST --robot-id DACH_TRON2A_XXX \
  --calibration-root /path/to/tron2_camera_calibration \
  --bundle /path/to/calibration_bundle.json \
  --camera-host USER@CAMERA_HOST
```

初次使用只读模式。核对分辨率、相机坐标系、镜头参数、时间同步和投影后，再考虑开启运动。相机页按键采集单帧，使用与曝光匹配的关节计算实际 TCP。未匹配到同步帧会提示超时。只指定标定目录和标定包时，可使用标定模型而不连接相机。

## 验收记录建议

记录机型、控制器固件版本、操作系统、工具版本、检查项目、实际反馈和中止原因。公开 issue 前移除 IP、设备编号、用户名、工作目录、标定包、SSH 信息和现场图像。

## v0.1.0 验收记录

在一台标准双夹爪 DACH TRON2A 上，通过本地浏览器和真实控制器完成以下检查。角度和开度来自 SDK 回读，无法代表其他设备的精度。TCP 差值比较本地计算与控制器报告值，未使用外部测量仪器。

| 检查 | 本次结果 |
| --- | --- |
| 只读连接、16 轴、夹爪与双臂 TCP | 蓝色目标对齐后，两侧 TCP 位置差均小于 0.05 mm，姿态差均小于 0.03° |
| 等待 46 秒再确认、修改输入、自碰撞目标 | 三项均被拦截，未发送控制命令 |
| 双夹爪 5% 后闭合 | 两侧反馈均进入目标 ±1 个百分点范围 |
| 头偏航和左腕横滚各增加 3° 后回位 | 每段 3 秒，左腕运动期间右臂最大角度变化小于 0.012° |
| 原厂 OpenPI Prepare、回停车位 | 各两段，结束时最大关节误差分别为 0.23° 和 0.21° 以内 |

可选头相机已用历史同步帧验证投影。验收时 ROS 2 图像和关节话题没有发布者，实时采集尚未验证。多段中止、阻塞请求和超时分支另有自动化测试。实际净空仍需现场确认。
