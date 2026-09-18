1: 遥操指令
• conda activate lerobot2

  cd /home/robot/lerobot

  python -m lerobot.scripts.lerobot_teleoperate \
    --teleop.type=keyboard_ee \
    --teleop.use_gripper=true \
    --robot.type=flexiv \
    --robot.robot_sn="Rizon 4s-063335" \
    --robot.gripper_backend=zerg_global_variables \
    --robot.zerg_command_timeout_s=5.0 \
    --robot.zerg_poll_period_s=0.05 \
    --robot.allow_unbounded_workspace=true \
    --robot.auto_clear_fault=true \
    --robot.cartesian_step_m=0.005 \
    --robot.max_linear_vel=0.10 \
    --fps=30

  键位：

  - A/D：X− / X+
  - W/S：Y+ / Y−
  - 0/1：Z− / Z+
  - C/O：Z-ERG-20C 闭合 / 张开
  - Esc：停止退出

  参数说明：
  • - --robot.gripper_backend=zerg_global_variables
    使用 Z-ERG-20C 的全局变量通信后端：LeRobot 写 zerg_cmd/zerg_cmd_seq，Parallel Program 通过
    flexiv_wib + Modbus RTU 控制夹爪。

  - --robot.zerg_command_timeout_s=5.0
    每次按 C 或 O 后，最多等待 5 秒让 Parallel Program 返回对应的 zerg_ack_seq 和成功结果。

  - --robot.zerg_poll_period_s=0.05
    等待夹爪响应时，每 0.05 秒（20 Hz）读取一次全局变量状态。

  - --robot.allow_unbounded_workspace=true
    允许不设置 LeRobot 的 TCP XYZ 软件边界。仅适合当前测试；正式运行建议配置 workspace_min/max。

  - --robot.auto_clear_fault=true
    程序连接时若检测到 Flexiv 故障，尝试调用 RDK ClearFault() 自动清除。若是碰撞、急停等安全故障，
    仍应先人工检查原因。

  - --robot.cartesian_step_m=0.005
    每个控制循环的键盘末端增量为 0.005 米，即 5 mm；按住按键时会连续发送增量命令。

  - --robot.max_linear_vel=0.10
    Flexiv TCP 最大线速度限制为 0.10 m/s。

  - --fps=30
    LeRobot 遥操主循环目标频率为 30 Hz；读取键盘、获取状态和下发机器人指令都按此频率执行