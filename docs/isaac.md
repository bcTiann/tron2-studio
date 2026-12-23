# Isaac Lab 与 RoboDojo

## 没有真机时

先按[仿真端配置](../integrations/robodojo/README.md)准备 Linux GPU 主机、Isaac Lab、RoboDojo 和资产。已安装旧版的用户需要将新版 `integrations/robodojo/overlay/env/robot_manager/robot_class/tron2.py` 同步到远端同名位置。若有本地修改，请合并 `body_cameras` 和相关导入。无需主控包、夹爪固件、设备编号或标定目录。

在桌面端设置 SSH 目标和仿真主机上的绝对路径，启动后点「连接仿真」。首次运行会校验公开机器人模型。

```bash
export ISAAC_HOST=user@gpu-box
export ISAAC_ROOT=/srv/RoboDojo-TRON2
uv run --locked --extra camera tron2-gui --studio-sources \
  --isaac-host "$ISAAC_HOST" --isaac-root "$ISAAC_ROOT" --isaac-task stack_bowls
```

[虚拟相机](../src/tron2_pose_studio/sim_camera.py)使用 640 × 480 无畸变针孔模型，主点 (320, 240)。头部焦距 370 px，跟随 head_pitch_Link。双腕焦距 330 px，跟随左右 wrist_roll，向夹指方向倾斜 15°。这些是按公开模型设计的仿真参数，不能用作真机标定。

每次启动和切换任务时，桌面端通过 SSH 把同一组内外参交给仿真进程，覆盖本次运行的相机设置，不写入远端标定文件。若看到 “Update the Tron2 GUI RoboDojo overlay”，请更新上面提到的适配器。复位后检查头部画面能看到桌面、左右腕能看到各自夹指，移动手臂时观察点云与桌面是否对齐。

## 使用实测参数

同时接入真机或要复现实测安装位置时，按[标定文件清单](studio-sources.md#runtime)准备完整参数，并在远端安装对应的 `calibration.json`。`ROBOT_ID` 与标定包的 `robot_accid` 一致。显式提供的标定不完整时会报错，不会替换为虚拟参数。

```bash
uv run --locked --extra camera tron2-gui --studio-sources \
  --robot-id "$ROBOT_ID" --calibration-root "$CALIBRATION_ROOT" --bundle "$BUNDLE" \
  --isaac-host "$ISAAC_HOST" --isaac-root "$ISAAC_ROOT" --isaac-task stack_bowls
```

打开 [Tron2 GUI](http://127.0.0.1:8767/)，在顶栏选「连接仿真」。这条命令只配置仿真源。要同时配置真机，请参阅[统一看板](studio-sources.md)。三路点云的融合与历史显示需要本机能执行支持 C++17 的 `c++`，编译不可用时退回单帧显示。

双臂待命 / Prepare 和双臂下垂 / Park 沿用示教器流程。待命与下垂互切必经侧展，前伸手臂回下垂时按需先抬高收肘。只在相邻步骤之间绕行，不跳过中间姿态。

## 选择任务

省略 `--isaac-task` 时启动叠积木。支持叠积木 `stack_blocks`、叠碗 `stack_bowls`、挂杯子 `hang_mugs`、推 T 形块 `push_T`、物品装箱 `pack_objects_into_box`、插试管 `insert_tubes`。每次点击启动只检查一次。没有合适的显卡时显示「无空闲显卡 / No GPU available」并退出。需要再次尝试时点击「重连 / Retry」。允许与其他任务共用某一张显卡时，启动前在 Mac 设置 `TRON2_ISAAC_SHARED_GPU` 为该卡编号。优先使用空卡，共用卡需至少有 8192 MiB 空余显存且采样时利用率低于 5%。终端打印任务、卡号和日志目录。关闭标签页会断开浏览器，结束仿真请点「关闭仿真进程」。

## 手臂、头部与夹爪

默认手臂和头部使用位置参考、显式 PD 和重力补偿。MoveJ 使用平滑关节插值，ServoJ 按时间顺序执行路点。不同驱动的轨迹细节可能不同。独立夹爪模型按物理子步输出力矩，接触、滑动和物体运动由 PhysX 求解。速度和力度均为 0–100 的指令刻度，力度 0 仍会夹持。实际开度取自关节反馈。参阅[夹爪模型和提起试验](../integrations/robodojo/overlay/env/robot_manager/robot_config/TRON2-grippers.md)。

- 顶栏任务名旁显示当前布局和可用总数，从 1 开始。点「重置 / Reset」恢复当前局的物体摆放、机器人姿态、头部和夹爪。浏览器刷新只重连当前仿真。
- 点任务名打开菜单。「上一局 / Previous」与「下一局 / Next」首尾相接。「随机布局 / Randomize」从其余可用布局中等概率选一局。
- 同任务使用 Isaac 的 `env.reset()`。切换任务会结束当前远端实例，自动启动所选任务的第 1 局。页面地址和 Viser 视角保持不变。断线后点「重连 / Retry」从该任务的第 1 局重新开始。
- 切换和重置会清除定格画面、旧点云及当前规划，收到新关节反馈后重新同步规划起点。执行动作或编辑关节时请先结束操作。

Tron2 GUI 仅接收关节、夹爪反馈与指令、三路 RGB-D、局号和帧状态。每次重置在仿真端重新读取初始关节目标并刷新相机渲染历史。过渡帧不发布，上一局已排队的图像和关节状态会被丢弃。

## 桌面坐标

TRON2 适配布局在远端 RoboDojo 的 `env/seed_manager/seed_manager.py` 中生成。上述六个任务加载时，桌上物体、支架和目标区一起向底座平移 18 cm（世界 Y 减 0.18 m）。每次重置均从原始布局重新计算，桌面、相机和底座保持原位。记录评测结果时请注明使用了 TRON2 适配布局。

以上六个任务共用 RoboDojo 的固定桌面配置。相对 `base_Link`，X 向前 9 到 119 cm，Y 向左 −63 到 77 cm，桌面 Z 为 −48 cm，厚 5 cm。网格、桌沿、规划碰撞体和扫描统计共用这些尺寸。相机点云保留原始标定，未平移或贴合桌面。真机和普通离线模式沿用各自原有配置。

更换场景时请同时核对 `env_cfg/scene/default.yml`、`env_cfg/robot/dual_tron2.yml` 和 `station/isaac.py` 中的固定桌面参数。此模式不读取仿真物体真值。

## 如何判断是否实时

- 场景初始化后，单台 TRON2 使用 RoboDojo 中的 `env/robot_manager/tron2_arm`。Isaac Lab 的 IdealPDActuator 每个物理步使用手臂和头部驱动提供的指令与最新反馈计算力矩。每个 300 Hz 仿真控制周期固定推进八个 1/2400 秒的物理步。单环境使用 CPU PhysX、Fabric 和 GPU 渲染。关闭反射、间接漫反射、半透明及抗锯齿以降低渲染成本。
- 每 5 个控制周期发送一组机器人状态，每 20 个控制周期采集三路 640×480 RGB-D。动作、完成回执和关节状态走独立的 SSH 连接。视频通过第二条 SSH 连接传输，远端需要可用的 python3。Mac 解码完成后，远端再取最新一组，传输慢时跳过中间画面。画面丢帧不会跳过 ServoJ 路点。
- 同一局的 RGB 复用变化很小的 16×16 像素块，更新区域使用 JPEG。毫米深度图用无损差分。重置或视频重连后首帧独立编码。
- 悬停连接按钮可查看「画面落后关节」。它比较解码时已收到的最新关节时间戳和该帧的采集时间戳，均来自仿真端。两路同时延迟时这个差值也可能很小。
- 顶栏倍率是远端仿真时间除以远端实际用时。FPS 是 Mac 接收并解码的三相机组数。悬停查看关节反馈频率和浏览器三张 RGB 图都加载完成的帧率。该值不含显示器刷新或端到端延迟。

## Tron2 GUI 场景与常驻画面

Tron2 GUI 在 Isaac 加载任务布局时移除外置相机支架 `Geometry.camera_stand`，保留桌子、任务物体、杯架等道具和机载相机。该操作只对当前仿真进程有效，不修改 RoboDojo 的共享资产、原始评测布局或其他评测进程。

三路画面默认常驻在左侧，窄屏在顶部横排。点击画面名称放大，再次点击或按 Esc 恢复。头部实时画面可直接拖动转头。进入「相机 / RGB-D」可切换常驻显示、定格取点或按来源开关点云。定格同时暂停三路画面和点云，仿真继续运行。
