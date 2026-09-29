"""Configuration for a Flexiv arm driven by Flexiv RDK 4.x."""

from dataclasses import dataclass, field

from ..config import RobotConfig


@RobotConfig.register_subclass("flexiv")
@dataclass
class FlexivRobotConfig(RobotConfig):
    """Cartesian incremental control settings for a Flexiv arm.

    ``robot_sn`` is the robot serial number expected by RDK 4 (not its IP
    address). Use the value shown by Flexiv's RDK examples or ``robot.info()``.
    """

    robot_sn: str = ""
    # Workstation Ethernet interface connected to the Flexiv control box.
    network_interface_whitelist: list[str] = field(default_factory=lambda: ["192.168.100.10"])
    enable_timeout_s: float = 30.0
    auto_clear_fault: bool = False
    zero_ft_sensor_on_connect: bool = True
    zero_ft_sensor_timeout_s: float = 10.0

    # Keyboard actions are unitless directions.  They are scaled to metres here.
    cartesian_step_m: float = 0.006
    max_cartesian_delta_m: float = 0.006
    angular_step_rad: float = 0.06
    max_angular_delta_rad: float = 0.06
    max_linear_vel: float = 0.20
    max_angular_vel: float = 0.65
    max_linear_acc: float = 0.50
    max_angular_acc: float = 1.0

    # Bounds are in the Flexiv WORLD frame, in metres.  They are deliberately
    # required unless the user explicitly acknowledges unbounded operation.
    workspace_min: list[float] | None = None
    workspace_max: list[float] | None = None
    allow_unbounded_workspace: bool = False

    # The gripper must first be enabled in Flexiv Elements > Settings > Device.
    # Flexiv-GN01 is the standard Flexiv Grav gripper connected through the
    # arm's tool connector; change this to the exact Elements device name when
    # another gripper is installed.
    use_gripper: bool = True
    # "flexiv_gn01" uses RDK's native Gripper API. "zerg_global_variables"
    # uses the deployed flexiv_wib/Modbus Parallel Program handshake.
    gripper_backend: str = "flexiv_gn01"
    gripper_name: str = "Flexiv-GN01"
    gripper_velocity_m_s: float = 0.03
    gripper_force_n: float = 20.0
    # The deployed Z-ERG Parallel Program waits up to 6 seconds for a move to
    # complete, so the client timeout must leave room for polling overhead.
    zerg_command_timeout_s: float = 8.0
    zerg_poll_period_s: float = 0.05
