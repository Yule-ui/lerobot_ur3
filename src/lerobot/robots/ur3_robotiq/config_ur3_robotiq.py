
from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@dataclass
class UR3RobotiqConfig:
    """UR3 + Robotiq 2F-140 configuration using RTDE and USB-RS485 Modbus RTU."""

    robot_ip: str = "192.168.1.10"

    observation_frequency: float = 30.0
    control_frequency: float = 125.0

    # UR RTDE servo parameters.
    servo_lookahead_time: float = 0.1
    servo_gain: int = 300
    servo_time: float = 0.1

    # Joint incremental control safety limits, in radians.
    max_joint_delta: float = 0.03
    max_joint_velocity: float = 0.8
    max_joint_acceleration: float = 1.0

    # TCP end-effector control. "position" uses servoL; "force" uses forceMode.
    control_space: str = "position"
    reference_frame: str = "base"
    max_tcp_delta: float = 0.01
    max_rotation_delta: float = 0.05
    tcp_velocity: float = 0.15
    tcp_acceleration: float = 0.15
    force_mode_task_frame: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    force_mode_type: int = 2
    force_mode_select_vector: list[int] = field(default_factory=lambda: [1, 1, 1, 1, 1, 1])
    force_mode_limits: list[float] = field(default_factory=lambda: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    force_kp: float = 1200.0
    force_kd: float = 600.0
    force_kp_rot: float = 2000.0
    force_kd_rot: float = 400.0
    force_pos_error_limit: float = 0.02
    force_vel_limit: float = 4.0
    force_gain_scaling: float = 1.0
    hold_current_pose_on_idle: bool = True

    home_pose: list[float] = field(default_factory=lambda: [0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

    # Robotiq 2F-140 via USB-RS485 Modbus RTU.
    use_gripper: bool = True
    gripper_port_name: str = "/dev/robotiq_gripper"
    gripper_baudrate: int = 115200
    gripper_slave_id: int = 9
    gripper_speed: int = 100
    gripper_force: int = 100

    # Error handling policy.
    auto_reconnect: bool = False
    raise_exception: bool = True

    # Cameras, e.g. wrist D435 RGB at 640x480@30.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


@RobotConfig.register_subclass("ur3_robotiq")
@dataclass
class UR3RobotiqRobotConfig(RobotConfig, UR3RobotiqConfig):
    pass
