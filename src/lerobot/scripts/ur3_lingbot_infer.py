"""Run UR3/Robotiq against the remote LingBot-VLA V2 service (read-only by default)."""

import logging
import math
import select
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial

import numpy as np

from lerobot.configs import parser
from lerobot.lingbot_remote.action_buffer import ActionBuffer
from lerobot.lingbot_remote.adapter import TASKS
from lerobot.lingbot_remote.client import check_dependencies, make_client
from lerobot.lingbot_remote.connection import RemoteConnectionError, wait_for_service
from lerobot.lingbot_remote.grasp_guard import GraspDescentCompensation, GraspExecutionGuard
from lerobot.lingbot_remote.grasp_height import load_height_profile
from lerobot.lingbot_remote.gripper import GripperExecutionFilter
from lerobot.lingbot_remote.runtime import InferenceWorker, JsonlLog, run_control_loop
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.ur3_robotiq import UR3RobotiqRobotConfig
from lerobot.utils.utils import init_logging


@dataclass
class UR3LingBotInferConfig:
    robot: RobotConfig = field(
        default_factory=lambda: UR3RobotiqRobotConfig(
            recording_action_mode="eef_relative",
            control_action_mode="eef_relative",
            reference_frame="base",
            control_space="position",
            gripper_binary_control=False,
            max_tcp_delta=0.01,
            camera_max_age_ms=200,
        )
    )
    server_host: str = "127.0.0.1"
    server_port: int = 8006
    expected_model_path: str | None = None
    robo_name: str = "ur3_robotiq_eef_relative"
    task: str = TASKS["0"]
    fps: float = 25.0
    dry_run: bool = True
    start_from_home: bool = False
    home_joint_tolerance_rad: float = 0.02
    # Optional small Z window for a first motion test, measured after homing.
    startup_z_band_m: float | None = None
    timeout_s: float = 5.0
    connect_timeout_s: float = 5.0
    transport_compression: str | None = None
    reconnect_delay_s: float = 1.0
    max_reconnect_delay_s: float = 10.0
    startup_timeout_s: float = 30.0
    connection_check_only: bool = False
    max_observation_age_s: float = 2.0
    max_chunk_age_s: float = 2.5
    chunk_length: int = 50
    gripper_min: float = 0.5
    gripper_max: float = 1.0
    gripper_execution_mode: str = "continuous"
    gripper_open_threshold: float = 0.6
    gripper_close_threshold: float = 0.8
    gripper_switch_confirm_steps: int = 3
    gripper_open_confirm_steps: int | None = None
    gripper_close_confirm_steps: int | None = None
    initialize_gripper: bool = False
    gripper_initial_position: float = 0.5
    gripper_init_timeout_s: float = 5.0
    gripper_position_tolerance: float = 0.03
    grasp_guard_enabled: bool = False
    grasp_require_contact: bool = True
    grasp_freeze_tcp_while_closing: bool = True
    grasp_block_lift_until_closed: bool = True
    stop_before_grasp: bool = False
    # Explicit opt-in: one base-Z descent before each physically rearmed close event.
    grasp_extra_descent_m: float = 0.0
    grasp_descent_speed_m_s: float = 0.01
    grasp_descent_timeout_s: float = 20.0
    grasp_close_timeout_s: float = 2.0
    gripper_status_max_age_s: float = 0.6
    grasp_snapshot_dir: str | None = None
    grasp_height_profile_path: str | None = None
    grasp_height_gate_timeout_s: float = 5.0
    grasp_home_tolerance_m: float = 0.005
    max_duration_s: float = 0.0
    interactive: bool = True
    log_path: str | None = None

    def __post_init__(self):
        if not isinstance(self.robot, UR3RobotiqRobotConfig):
            raise ValueError("This entrypoint supports only robot.type=ur3_robotiq.")
        if self.robot.control_space != "position" or self.robot.reference_frame != "base":
            raise ValueError("Remote EEF actions require position control and reference_frame=base.")
        if self.robot.recording_action_mode != "eef_relative" or not self.robot.use_gripper:
            raise ValueError("The trained 17D state requires eef_relative and use_gripper=true.")
        if self.robot.control_action_mode != "eef_relative":
            raise ValueError("Use robot.control_action_mode=eef_relative for the remote 8D action interface.")
        if not self.robot.raise_exception:
            raise ValueError("Remote control requires robot.raise_exception=true to stop on hardware faults.")
        if self.robot.gripper_binary_control:
            raise ValueError(
                "Use gripper_binary_control=false to match the recorded continuous gripper targets."
            )
        if not {"camera_global", "camera_wrist"}.issubset(self.robot.cameras):
            raise ValueError("Both recording cameras are required.")
        for camera in self.robot.cameras.values():
            if getattr(camera, "color_mode", "rgb") != "rgb":
                raise ValueError("Remote inference requires RGB camera frames.")
        if self.task not in TASKS.values():
            raise ValueError("Use one of the three recorded task descriptions (block 0, 2 or 6).")
        if self.transport_compression not in (None, "deflate"):
            raise ValueError("transport_compression must be null or 'deflate'.")
        for name in (
            "fps",
            "timeout_s",
            "connect_timeout_s",
            "reconnect_delay_s",
            "max_reconnect_delay_s",
            "startup_timeout_s",
            "max_observation_age_s",
            "max_chunk_age_s",
            "home_joint_tolerance_rad",
            "gripper_init_timeout_s",
            "grasp_close_timeout_s",
            "gripper_status_max_age_s",
            "grasp_height_gate_timeout_s",
            "grasp_home_tolerance_m",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.start_from_home:
            if len(self.robot.home_pose) != 6 or not all(math.isfinite(q) for q in self.robot.home_pose):
                raise ValueError("robot.home_pose must contain six finite joint angles in radians.")
            for name in ("max_joint_velocity", "max_joint_acceleration"):
                if not math.isfinite(getattr(self.robot, name)) or getattr(self.robot, name) <= 0:
                    raise ValueError(f"robot.{name} must be finite and positive.")
        if self.startup_z_band_m is not None and (
            not math.isfinite(self.startup_z_band_m) or self.startup_z_band_m <= 0
        ):
            raise ValueError("startup_z_band_m must be finite and positive, or null.")
        if not math.isfinite(self.max_duration_s) or self.max_duration_s < 0:
            raise ValueError("max_duration_s must be finite and non-negative.")
        if self.max_reconnect_delay_s < self.reconnect_delay_s:
            raise ValueError("max_reconnect_delay_s must be >= reconnect_delay_s.")
        if not 1 <= self.server_port <= 65535 or self.chunk_length != 50:
            raise ValueError("Use a valid port and chunk_length=50 for the deployed model.")
        if not 0 <= self.gripper_min <= self.gripper_max <= 1:
            raise ValueError("Gripper limits must satisfy 0 <= min <= max <= 1.")
        GripperExecutionFilter(
            self.gripper_execution_mode,
            self.gripper_min,
            self.gripper_max,
            self.gripper_open_threshold,
            self.gripper_close_threshold,
            self.gripper_switch_confirm_steps,
            self.gripper_open_confirm_steps,
            self.gripper_close_confirm_steps,
        )
        if not math.isfinite(self.gripper_initial_position) or not 0 <= self.gripper_initial_position <= 1:
            raise ValueError("gripper_initial_position must be in [0, 1]")
        if (
            self.initialize_gripper
            and not self.gripper_min <= self.gripper_initial_position <= self.gripper_max
        ):
            raise ValueError("gripper_initial_position must be within the configured gripper range")
        if (
            not math.isfinite(self.gripper_position_tolerance)
            or not 0 < self.gripper_position_tolerance <= 0.1
        ):
            raise ValueError("gripper_position_tolerance must be in (0, 0.1]")
        if self.grasp_guard_enabled:
            if self.gripper_execution_mode != "hysteresis":
                raise ValueError("Grasp coordination requires gripper_execution_mode=hysteresis")
            GraspExecutionGuard(
                self.gripper_max,
                self.grasp_close_timeout_s,
                self.gripper_status_max_age_s,
                require_contact=self.grasp_require_contact,
                freeze_tcp_while_closing=self.grasp_freeze_tcp_while_closing,
                block_lift_until_closed=self.grasp_block_lift_until_closed,
            )
        if self.stop_before_grasp and not self.grasp_guard_enabled:
            raise ValueError("stop_before_grasp requires grasp_guard_enabled=true")
        if not math.isfinite(self.grasp_extra_descent_m) or not 0 <= self.grasp_extra_descent_m <= 0.05:
            raise ValueError("grasp_extra_descent_m must be in [0, 0.05]")
        if self.grasp_extra_descent_m > 0:
            if not self.grasp_guard_enabled:
                raise ValueError("Extra descent requires grasp_guard_enabled=true")
            GraspDescentCompensation(
                self.grasp_extra_descent_m, self.grasp_descent_speed_m_s, self.grasp_descent_timeout_s
            )
        if self.grasp_height_profile_path:
            load_height_profile(self.grasp_height_profile_path)
            if not self.grasp_guard_enabled:
                raise ValueError("Grasp height profile requires grasp_guard_enabled=true")
            if not self.dry_run and not self.start_from_home:
                raise ValueError(
                    "Grasp height profile requires start_from_home=true to verify the TCP reference"
                )
        for name in ("max_tcp_delta", "max_rotation_delta", "tcp_velocity", "tcp_acceleration"):
            if not math.isfinite(getattr(self.robot, name)) or getattr(self.robot, name) <= 0:
                raise ValueError(f"robot.{name} must be finite and positive.")
        if (
            self.robot.min_tcp_z is not None
            and self.robot.max_tcp_z is not None
            and self.robot.min_tcp_z > self.robot.max_tcp_z
        ):
            raise ValueError("min_tcp_z must be <= max_tcp_z.")
        for name in ("min_tcp_z", "max_tcp_z"):
            bound = getattr(self.robot, name)
            if bound is not None and not math.isfinite(bound):
                raise ValueError(f"robot.{name} must be finite or null.")
        # One servo command per control period; preserve observation/state schema.
        self.robot.servo_time = 1.0 / self.fps


def poll_stdin_command():
    if not sys.stdin.isatty() or not select.select([sys.stdin], [], [], 0)[0]:
        return None
    command = sys.stdin.readline().strip().lower()
    if command in ("q", "quit"):
        return "quit"
    if command in ("r", "reset"):
        return "reset"
    if command in TASKS:
        return TASKS[command]
    logging.warning(
        "无法识别输入 %r；一次输入一个命令并按 Enter：0、2、6 切换任务，r 重置，q 退出。"
        "例如先输入 2 并按 Enter，稍后输入 6 并按 Enter；不要输入组合命令 2、6。",
        command,
    )
    return None


def prepare_start_pose(robot, cfg: UR3LingBotInferConfig, emit) -> None:
    """Finish homing before any model request; dry-run never commands hardware."""
    if cfg.dry_run:
        if cfg.start_from_home:
            logging.info("dry_run=true：跳过回 home，不发送运动指令。")
            emit("home_skipped", reason="dry_run", target_joints=cfg.robot.home_pose)
        return
    if cfg.start_from_home:
        logging.info("先回 home，目标关节角(rad)：%s", cfg.robot.home_pose)
        emit("home_start", target_joints=cfg.robot.home_pose)
        robot.go_home()  # Existing blocking moveJ; inference worker has not started.
        actual = np.asarray(robot.rtde_receive.getActualQ(), dtype=float)
        target = np.asarray(cfg.robot.home_pose, dtype=float)
        if actual.shape != (6,) or not np.isfinite(actual).all():
            raise RuntimeError("Invalid measured joint positions after homing; inference cancelled.")
        error = float(np.abs(actual - target).max())
        if error > cfg.home_joint_tolerance_rad:
            raise RuntimeError(
                f"Home not reached: max joint error {error:.6f} rad exceeds "
                f"{cfg.home_joint_tolerance_rad:.6f}; inference cancelled."
            )
        emit("home_complete", actual_joints=actual.tolist(), max_joint_error_rad=error)
        logging.info("已确认到达 home，最大关节误差 %.6f rad；接下来启动推理。", error)
    if cfg.startup_z_band_m is not None:
        pose = np.asarray(robot.rtde_receive.getActualTCPPose(), dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError("Invalid measured TCP pose; inference cancelled.")
        z = float(pose[2])
        lower = z - cfg.startup_z_band_m
        upper = z + cfg.startup_z_band_m
        # Preserve stricter explicit workspace bounds.
        if cfg.robot.min_tcp_z is not None:
            lower = max(lower, cfg.robot.min_tcp_z)
        if cfg.robot.max_tcp_z is not None:
            upper = min(upper, cfg.robot.max_tcp_z)
        if not lower <= z <= upper:
            raise RuntimeError("Starting TCP height is outside configured Z bounds; inference cancelled.")
        cfg.robot.min_tcp_z, cfg.robot.max_tcp_z = lower, upper
        emit("startup_z_bounds", current_z=z, min_tcp_z=lower, max_tcp_z=upper)
        logging.info("推理目标 Z 限制：%.4f～%.4f m（按启动位姿测量）。", lower, upper)
    if cfg.grasp_height_profile_path:
        profile = load_height_profile(cfg.grasp_height_profile_path)
        actual = np.asarray(robot.rtde_receive.getActualTCPPose(), dtype=float)
        reference = np.asarray(profile["home_tcp_xyz_m"])
        if actual.shape != (6,) or not np.isfinite(actual).all():
            raise RuntimeError("Invalid TCP pose while verifying grasp height profile")
        error = float(np.linalg.norm(actual[:3] - reference))
        if error > cfg.grasp_home_tolerance_m:
            raise RuntimeError(
                f"Home TCP differs from the recording reference by {error:.4f}m; "
                "check TCP calibration before using the grasp height profile"
            )
        emit(
            "grasp_profile_home_verified",
            actual_tcp_xyz=actual[:3].tolist(),
            reference_tcp_xyz=reference.tolist(),
            error_m=error,
        )
    if cfg.initialize_gripper:
        prepare_gripper(robot, cfg, emit)


def prepare_gripper(robot, cfg: UR3LingBotInferConfig, emit) -> None:
    """Match the recording's initial opening, before the first policy observation."""
    if cfg.dry_run:
        emit("gripper_init_skipped", reason="dry_run")
        return
    target = cfg.gripper_initial_position
    logging.info("推理前设置夹爪初始位置 %.3f，等待实测确认。", target)
    emit("gripper_init_start", target=target)
    robot.gripper.set_position(target)
    deadline = time.monotonic() + cfg.gripper_init_timeout_s
    status = None
    while time.monotonic() < deadline:
        status = robot.gripper.get_status()
        if status["gFLT"] not in (0, 9):
            raise RuntimeError(f"Gripper fault while initializing: {status}")
        actual = int(status["gPO"]) / 255.0
        if (
            status["gFLT"] == 0
            and status["gACT"] == 1
            and status["gSTA"] == 3
            and abs(status["gPR"] / 255.0 - target) <= 1 / 255
            and status["gOBJ"] == 3
            and abs(actual - target) <= cfg.gripper_position_tolerance
        ):
            emit("gripper_init_complete", target=target, actual=actual, status=status)
            logging.info("夹爪初始位置已确认 %.3f；接下来启动推理。", actual)
            return
        time.sleep(0.05)
    raise RuntimeError(
        f"Gripper did not reach initial position before timeout; inference cancelled: {status}"
    )


@parser.wrap()
def infer(cfg: UR3LingBotInferConfig):
    init_logging()
    check_dependencies()  # Fail before connecting hardware if transport isn't installed.
    log_path = cfg.log_path or f"outputs/ur3_lingbot/infer_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    log = JsonlLog(log_path)
    # Verify the tunnel and the actual service before hardware connection or gripper activation.
    try:
        metadata = wait_for_service(
            cfg.server_host,
            cfg.server_port,
            timeout_s=cfg.timeout_s,
            connect_timeout_s=cfg.connect_timeout_s,
            startup_timeout_s=cfg.startup_timeout_s,
            check_once=cfg.connection_check_only,
            client_factory=partial(make_client, compression=cfg.transport_compression),
            emit=log.emit,
        )
        if cfg.expected_model_path is not None and metadata.get("model_path") != cfg.expected_model_path:
            log.emit(
                "startup_model_mismatch",
                expected_model_path=cfg.expected_model_path,
                actual_model_path=metadata.get("model_path"),
            )
            raise RuntimeError(
                f"Server model mismatch: expected {cfg.expected_model_path!r}, "
                f"received {metadata.get('model_path')!r}; hardware was not connected."
            )
    except RemoteConnectionError as exc:
        logging.error("LingBot 连接检查失败，尚未连接硬件：%s", exc)
        log.emit("startup_connection_error", **exc.as_dict())
        log.close()
        raise SystemExit(2) from None
    except BaseException:
        log.close()
        raise
    if cfg.connection_check_only:
        log.close()
        return
    robot = make_robot_from_config(cfg.robot)
    buffer = ActionBuffer(cfg.max_chunk_age_s)
    worker = InferenceWorker(
        buffer,
        partial(
            make_client,
            cfg.server_host,
            cfg.server_port,
            cfg.timeout_s,
            cfg.connect_timeout_s,
            compression=cfg.transport_compression,
        ),
        cfg.task,
        robo_name=cfg.robo_name,
        chunk_length=cfg.chunk_length,
        max_observation_age_s=cfg.max_observation_age_s,
        reconnect_delay_s=cfg.reconnect_delay_s,
        max_reconnect_delay_s=cfg.max_reconnect_delay_s,
        expected_model_path=cfg.expected_model_path,
        emit=log.emit,
    )
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: worker.stop())
    started = False
    logging.info("dry_run=%s; telemetry=%s", cfg.dry_run, log_path)
    logging.info("transport_compression=%s；control_fps=%.1f", cfg.transport_compression, cfg.fps)
    logging.info("一次输入一个命令并按 Enter：0、2、6 切换任务；r 重置；q 退出。")
    logging.info("start_from_home=%s；任务切换不自动回 home。", cfg.start_from_home)
    if cfg.grasp_extra_descent_m > 0:
        logging.info(
            "额外下探 %.1f cm，速度 %.1f cm/s：在首次确认闭爪前触发，反馈到位后闭爪；下探中 r/切任务会退出。",
            cfg.grasp_extra_descent_m * 100,
            cfg.grasp_descent_speed_m_s * 100,
        )
    if cfg.grasp_guard_enabled:
        logging.info("grasp_freeze_tcp_while_closing=%s", cfg.grasp_freeze_tcp_while_closing)
        logging.info(
            "grasp_require_contact=%s；为 false 时允许闭合未检测到接触后继续推理。", cfg.grasp_require_contact
        )
    if cfg.max_duration_s > 0:
        logging.info("读取观测开始后最多运行 %.1f 秒，到时正常退出。", cfg.max_duration_s)
    else:
        logging.info("持续运行，输入 q 并按 Enter 或按 Ctrl+C 退出。")
    try:
        robot.connect(read_only=cfg.dry_run)
        log.emit(
            "session_start",
            dry_run=cfg.dry_run,
            server_host=cfg.server_host,
            server_port=cfg.server_port,
            transport_compression=cfg.transport_compression,
            task=cfg.task,
            fps=cfg.fps,
            grasp_guard_enabled=cfg.grasp_guard_enabled,
            grasp_require_contact=cfg.grasp_require_contact,
            grasp_freeze_tcp_while_closing=cfg.grasp_freeze_tcp_while_closing,
            grasp_block_lift_until_closed=cfg.grasp_block_lift_until_closed,
            stop_before_grasp=cfg.stop_before_grasp,
            grasp_extra_descent_m=cfg.grasp_extra_descent_m,
        )
        prepare_start_pose(robot, cfg, log.emit)
        if worker.stop_event.is_set():
            return
        worker.start()
        started = True
        run_control_loop(
            robot,
            worker,
            fps=cfg.fps,
            dry_run=cfg.dry_run,
            max_duration_s=cfg.max_duration_s,
            gripper_min=cfg.gripper_min,
            gripper_max=cfg.gripper_max,
            gripper_execution_mode=cfg.gripper_execution_mode,
            gripper_open_threshold=cfg.gripper_open_threshold,
            gripper_close_threshold=cfg.gripper_close_threshold,
            gripper_switch_confirm_steps=cfg.gripper_switch_confirm_steps,
            gripper_open_confirm_steps=cfg.gripper_open_confirm_steps,
            gripper_close_confirm_steps=cfg.gripper_close_confirm_steps,
            grasp_guard_enabled=cfg.grasp_guard_enabled,
            grasp_require_contact=cfg.grasp_require_contact,
            grasp_freeze_tcp_while_closing=cfg.grasp_freeze_tcp_while_closing,
            grasp_block_lift_until_closed=cfg.grasp_block_lift_until_closed,
            stop_before_grasp=cfg.stop_before_grasp,
            grasp_extra_descent_m=cfg.grasp_extra_descent_m,
            grasp_descent_speed_m_s=cfg.grasp_descent_speed_m_s,
            grasp_descent_timeout_s=cfg.grasp_descent_timeout_s,
            grasp_close_timeout_s=cfg.grasp_close_timeout_s,
            gripper_status_max_age_s=cfg.gripper_status_max_age_s,
            grasp_snapshot_dir=cfg.grasp_snapshot_dir,
            grasp_height_profile_path=cfg.grasp_height_profile_path,
            grasp_height_gate_timeout_s=cfg.grasp_height_gate_timeout_s,
            poll_command=poll_stdin_command if cfg.interactive else lambda: None,
            emit=log.emit,
        )
    except KeyboardInterrupt:
        logging.info("Interrupted; stopping inference.")
    except Exception as exc:
        log.emit("fatal_error", error=f"{type(exc).__name__}: {exc}")
        logging.error("推理中断：%s: %s；开始清理硬件连接。", type(exc).__name__, exc)
        raise
    finally:
        worker.stop()
        try:
            robot.stop_motion()
        finally:
            if started:
                worker.join(cfg.timeout_s + cfg.connect_timeout_s + 3)
            robot.disconnect()
            signal.signal(signal.SIGTERM, previous_sigterm)
            log.emit("session_end", **buffer.status())
            log.close()


if __name__ == "__main__":
    infer()
