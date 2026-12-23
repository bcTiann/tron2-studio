# TRON2 仿真夹爪

共享定义位于 `env/robot_manager/robot_config/tron2_gripper.py`。控制量为归一化开度，0 表示闭合，1 表示全开。RoboDojo 的 `Tron2Left`、`Tron2Right`、Isaac Lab 的初始化及 Tron2 GUI 的 Isaac 适配器使用同一标定。实际夹住物体时，反馈开度可大于闭合指令。

## RoboDojo

使用标准的 `env.take_action` 或 `take_action_batch`，将 `left_ee_joint_state` 和 `right_ee_joint_state` 分别设为单元素开度数组，如 `[0.0]`。其余关节照常提供。不要预先把开度转换为弧度。独立创建评测环境时按原生评测流程在 reset 之后调用 run_reward 和 get_score，避免空检查列表让第一步就判定结束。

## 直接使用 Isaac Lab 训练

以下示例在策略侧更新关节位置目标。先绑定一次，再在每个控制步写入同一份关节目标，最后由现有环境执行仿真步。

```python
from env.robot_manager.robot_config.tron2_gripper import Tron2Grippers

# Once after the articulation is initialized.
grippers = Tron2Grippers(robot.joint_names)

# At each step, openings has shape (num_envs, 2), ordered left then right.
# Use a floating-point tensor with the same dtype and device as targets.
targets = robot.data.joint_pos_target.clone()
grippers.set_opening(targets, openings)
robot.set_joint_position_target(targets)

# After stepping the simulator and updating robot state.
observed = grippers.opening(robot.data.joint_pos)
```

若策略动作范围为 [−1, 1]，先按约定转换到 [0, 1]，例如 `openings = (actions.clamp(-1, 1) + 1) / 2`。直接写底层关节角的旧代码需要显式采用此接口。加载裸 USD 不会自动改变策略动作的含义。

`python -m unittest discover -s tests -p test_tron2_grip_model.py` 可以从仓库根目录运行回归测试。

## 默认驱动模型

Tron2 GUI、RoboDojo 和直接创建的 Tron2 实例共用 `env/robot_manager/tron2_grip.py`。默认的 `model` 夹爪只用 Python 标准库和机械开度标定。它不读取固件、物体位姿、碰撞标签或抓取成功标志。接触、滑移与物体运动由 PhysX 求解。真机指令通道和手臂、头部控制器各自独立。

- 每侧输入是开度、速度、力度三个 0 到 100 的刻度。速度和力度默认均为 50。单机器人可以调用 `env.sim.tron2_arm.fingers.command(0, 80, 25, 40)`。侧别 0 为左，1 为右。策略更新开度时会保留该侧速度和力度。重置后重新初始化。
- 每个物理子步读取两侧曲柄角，输出两个曲柄力矩。每个环境独立保存角度历史。模型在 CPU 上逐环境执行。直接使用 Isaac Lab 时建议每个物理步调用一次 `write_data_to_sim`，步长 1/2400 秒。RoboDojo 初始化把 4 ms 拆成 10 步，Arm 驱动把 300 Hz 的一拍拆成 8 步。
- 机械行程、驱动轴 ±2 N·m 上限、每侧六个转动关节 0.0005 kg·m² 的附加惯量均来自 TRON2A 的 URDF 和 XML。隐式夹爪刚度与阻尼为零。请勿再叠加位置驱动。
- 速度曲线按空载开度从 10 到 70 的行程时间标定。实测样机在速度 15、50、80 三档约需 547、476、297 ms。模型在接近目标时减速，最大指令开度取 95%。
- 闭合遇阻约 40 ms 后转为持续夹持。力度刻度 20、50、80 分别对应约 0.50、1.25、2.00 N·m 的静态驱动力矩。更低和更高的刻度取平台值。运行中调力度无需松爪。松开应发送更大的开度，力度 0 仍会夹持。这些数值来自仿真输入输出对照，未测真机指尖力。
- 需要对照时，已安装可选固件后端的研究环境可在启动前指定 `TRON2_GRIPPER_BACKEND=firmware`。未设置时始终选择 `model`。只在显式选择时加载可选后端。

## 复验

在 RoboDojo 根目录执行。第一条只需要 Python，第二条需要已配置的 Isaac Lab 和 TRON2 资产。

```bash
python -m unittest discover -s tests -p test_tron2_grip_model.py
python -m scripts.check_tron2_grip
BLOCK_WIDTH_MM=54 python -m scripts.check_tron2_grip
```

提起测试把质量 100 g 的方块置于指间，在零重力下闭合后恢复重力，随后用肩关节抬升、停留并松开。记录方块在夹爪坐标系中的位移。物体位姿仅用于设置测试场景和计算指标。这个测试不包含从桌面找物、接近或对齐的过程，也没有验证杯碗的抓取成功率。
