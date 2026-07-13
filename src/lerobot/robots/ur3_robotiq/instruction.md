1:
遥操指令
python -m lerobot.scripts.lerobot_teleoperate \
    --robot.type=ur3_robotiq \
    --robot.robot_ip=192.168.1.10 \
    --robot.use_gripper=true \
    --robot.control_space=position \
    --robot.reference_frame=base \
    --teleop.type=gamepad \
    --fps=25
2：
Xbox 手柄控制说明:
  左摇杆 X 轴 左/右: TCP X 方向平移
  左摇杆 Y 轴 上/下: TCP Y 方向平移
  右摇杆 Y 轴 上/下: TCP Z 方向平移
  RB + 左摇杆 X 轴 左/右: 绕 TCP Z 轴旋转
  LB + 右摇杆 X 轴 左/右: 绕 TCP X 轴旋转
  LB + 右摇杆 Y 轴 上/下: 绕 TCP Y 轴旋转
  RT: 闭合夹爪
  LT: 打开夹爪
3：
