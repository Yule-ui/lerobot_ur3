
from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig

from ..config import RobotConfig


@dataclass
class UR3RobotiqConfig:
    """UR3 + Robotiq 2F-140 配置：机械臂通过 RTDE 控制，夹爪通过 USB-RS485 Modbus RTU 控制。"""

    # UR 控制柜 IP 地址；ur_rtde 会连接这个地址的 RTDE 端口控制机械臂。
    robot_ip: str = "192.168.1.10"

    # 观测读取频率，单位 Hz；用于读取关节角、TCP 位姿、夹爪状态等观测数据。
    observation_frequency: float = 30.0
    # 控制计算频率，单位 Hz；forceMode 等控制逻辑会参考这个频率做周期计算。
    control_frequency: float = 125.0

    # UR RTDE servo 参数，仅在 servoL/servoJ 类实时伺服控制中使用。
    # 前瞻时间，单位秒；越大轨迹越平滑，但响应会更钝，UR 推荐范围通常是 0.03~0.2。
    servo_lookahead_time: float = 0.1
    # servo 增益；越大越紧跟目标，但过大可能导致抖动。
    servo_gain: int = 300
    # 每次 servo 指令的持续时间，单位秒；通常应与主循环周期接近或略大。
    servo_time: float = 0.1

    # 关节空间增量控制限制，主要保留给关节控制/回零等逻辑使用，单位为弧度或弧度制速度。
    # 单次动作允许的最大关节角增量，单位 rad。
    max_joint_delta: float = 0.03
    # moveJ/go_home 等关节运动的最大速度，单位 rad/s。
    max_joint_velocity: float = 0.8
    # moveJ/go_home 等关节运动的最大加速度，单位 rad/s^2。
    max_joint_acceleration: float = 1.0

    # TCP 末端控制模式。"position" 使用 servoL 做位姿伺服；"force" 使用 forceMode 做柔顺/力控制。
    control_space: str = "position"
    # tcp_delta 保持原有数据格式；eef_relative 仍用手柄和 servoL，但记录
    # [相对 TCP 平移(3), 相对 quaternion xyzw(4), 夹爪绝对目标(1)]。
    recording_action_mode: str = "tcp_delta"
    # 执行动作接口；默认保持手柄欧拉角增量。远程推理使用 eef_relative quaternion。
    control_action_mode: str = "tcp_delta"
    # TCP 增量参考坐标系。"base" 表示基坐标系；如果代码支持其他值，可扩展为 TCP/local 坐标系。
    reference_frame: str = "base"
    # 单次控制循环允许的最大 TCP 平移增量，单位 m；用于限制遥操输入过大。
    max_tcp_delta: float = 0.02
    # 单次控制循环允许的最大 TCP 姿态增量，单位 rad；用于限制旋转输入过大。
    max_rotation_delta: float = 0.05
    # TCP Z 方向安全下限，单位 m；None 表示不启用。用于防止策略把末端压到桌面。
    min_tcp_z: float | None = None
    # TCP Z 方向安全上限，单位 m；None 表示不启用。通常调试桌面任务时可以先不设置。
    max_tcp_z: float | None = None
    # servoL/moveL 的目标 TCP 速度，单位 m/s。
    tcp_velocity: float = 0.20
    # servoL/moveL 的目标 TCP 加速度，单位 m/s^2。
    tcp_acceleration: float = 0.20
    # forceMode 的任务坐标系，格式为 [x, y, z, rx, ry, rz]；通常全 0 表示使用基准任务帧。
    force_mode_task_frame: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # forceMode 类型；UR 中常用 2 表示力坐标系按任务帧解释。
    force_mode_type: int = 2
    # forceMode 选择向量；每一维 1 表示该轴启用 forceMode 控制，0 表示不启用。
    force_mode_select_vector: list[int] = field(default_factory=lambda: [1, 1, 1, 1, 1, 1])
    # forceMode 每个自由度的限制，[Fx,Fy,Fz,Tx,Ty,Tz] 或对应速度/偏差限制，具体含义由 UR forceMode 类型决定。
    force_mode_limits: list[float] = field(default_factory=lambda: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    # forceMode 平移方向比例增益；位置误差越大，输出力越大。
    force_kp: float = 1200.0
    # forceMode 平移方向微分增益；用于抑制速度和振荡。
    force_kd: float = 600.0
    # forceMode 旋转方向比例增益；姿态误差越大，输出力矩越大。
    force_kp_rot: float = 2000.0
    # forceMode 旋转方向微分增益；用于抑制角速度和姿态振荡。
    force_kd_rot: float = 400.0
    # forceMode 计算力时允许使用的最大位置误差，单位 m；防止误差过大导致输出力过猛。
    force_pos_error_limit: float = 0.02
    # forceMode 速度误差限幅，单位通常为 m/s；用于限制阻尼项输出。
    force_vel_limit: float = 4.0
    # forceMode 输出力/力矩整体缩放系数；当前代码中可用于整体调小或调大柔顺控制力度。
    force_gain_scaling: float = 1.0
    # 遥杆无输入时是否保持当前 TCP 位姿；True 时会锁住空闲瞬间的位置。
    hold_current_pose_on_idle: bool = True

    # 回零/初始姿态，6 个关节角，单位 rad；顺序对应 UR3_JOINT_NAMES。
    # 由角度 (66, -120, 78, -90, -74, 340) 转换得到。
    home_pose: list[float] = field(
        default_factory=lambda: [1.15192, -2.09440, 1.36136, -1.57080, -1.29154, 5.93412]
    )

    # Robotiq 2F-140 夹爪配置：通过 USB-RS485 Modbus RTU 直接控制，不依赖 URCap socket。
    # 是否启用夹爪；False 时只控制 UR3 机械臂，不连接 Modbus 夹爪。
    use_gripper: bool = True
    # USB-RS485 串口设备名；建议用 udev 规则固定为 /dev/robotiq_gripper。
    gripper_port_name: str = "/dev/robotiq_gripper"
    # Modbus RTU 波特率；Robotiq 2F 常用 115200。
    gripper_baudrate: int = 115200
    # Modbus 从站 ID；Robotiq 2F 默认通常为 9。
    gripper_slave_id: int = 9
    # 夹爪运动速度，范围 0~255；数值越大运动越快。
    gripper_speed: int = 128
    # 夹爪夹持力，范围 0~255；数值越大夹持力越大。
    gripper_force: int = 96
    # 是否把策略输出的连续 gripper 值转换为二值开/闭命令。
    # ACT 是回归模型，直接把 0~1 连续值发给夹爪容易在抓取后漂到半开，因此默认启用。
    gripper_binary_control: bool = True
    # gripper 输出大于等于该阈值时锁定为闭合。
    gripper_close_threshold: float = 0.65
    # gripper 输出小于等于该阈值时锁定为打开。
    gripper_open_threshold: float = 0.35

    # 错误处理策略
    # 是否在连接断开后自动重连；当前主要是预留策略位，具体行为取决于 robot 实现。
    auto_reconnect: bool = False
    # 遇到错误时是否抛出异常；True 便于调试，False 可用于更宽松的在线运行。
    raise_exception: bool = True
    # 读取相机最新帧时允许的最大帧龄，单位 ms。策略推理较慢时 500ms 默认值容易误报过期。
    camera_max_age_ms: int = 2000

    # 相机配置字典；key 是相机名称，value 是 CameraConfig。
    # camera_wrist: Intel RealSense D455，序列号 327522300658，RGB 640x480@30。
    # camera_global: Intel RealSense D435I，序列号 250222072330，RGB 640x480@30。
    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "camera_wrist": RealSenseCameraConfig(
                serial_number_or_name="327522300658",
                width=640,
                height=480,
                fps=30,
                use_rgb=True,
                use_depth=False,
            ),
            "camera_global": RealSenseCameraConfig(
                serial_number_or_name="250222072330",
                width=640,
                height=480,
                fps=30,
                use_rgb=True,
                use_depth=False,
            ),
        }
    )


@RobotConfig.register_subclass("ur3_robotiq")
@dataclass
class UR3RobotiqRobotConfig(RobotConfig, UR3RobotiqConfig):
    pass
