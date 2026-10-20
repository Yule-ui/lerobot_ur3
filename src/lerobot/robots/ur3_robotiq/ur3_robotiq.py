#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from contextlib import suppress
from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation as R

from lerobot.cameras import make_cameras_from_configs
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import require_package

from ..robot import Robot
from .config_ur3_robotiq import UR3RobotiqRobotConfig
from .robotiq_modbus import RobotiqModbusError, RobotiqModbusGripper

logger = logging.getLogger(__name__)

UR3_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]
TCP_DELTA_KEYS = ["delta_x", "delta_y", "delta_z", "delta_rx", "delta_ry", "delta_rz"]
TCP_KEYS = ["tcp.x", "tcp.y", "tcp.z", "tcp.rx", "tcp.ry", "tcp.rz"]
TCP_QUAT_KEYS = ["tcp.qx", "tcp.qy", "tcp.qz", "tcp.qw"]
TCP_TARGET_KEYS = [
    "tcp.target_x", "tcp.target_y", "tcp.target_z",
    "tcp.target_rx", "tcp.target_ry", "tcp.target_rz",
]
EEF_RELATIVE_KEYS = [
    "eef.delta_x", "eef.delta_y", "eef.delta_z",
    "eef.delta_qx", "eef.delta_qy", "eef.delta_qz", "eef.delta_qw",
]


class UR3Robotiq(Robot):
    """UR3 arm controlled with ``ur_rtde`` plus a Robotiq 2F-140 gripper."""

    config_class = UR3RobotiqRobotConfig
    name = "ur3_robotiq"

    def __init__(self, config: UR3RobotiqRobotConfig):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self.rtde_control = None
        self.rtde_receive = None
        self._read_only = False
        self.gripper = (
            RobotiqModbusGripper(
                port=config.gripper_port_name,
                baudrate=config.gripper_baudrate,
                slave_id=config.gripper_slave_id,
                speed=config.gripper_speed,
                force=config.gripper_force,
            )
            if config.use_gripper
            else None
        )
        self._force_hold_pose: list[float] | None = None
        self._last_gripper_observation = {
            "gripper.pos": 0.0,
            "gripper.object": 0,
            "gripper.fault": 0,
        }
        self._last_gripper_observation_time = 0.0
        self._gripper_observation_period_s = 0.5
        self._last_gripper_command: float | None = None
        self._last_gripper_sent_position: float | None = None
        self._last_gripper_status: dict | None = None

    @property
    def _joint_observation_features(self) -> dict[str, type]:
        return {f"{joint}.pos": float for joint in UR3_JOINT_NAMES}

    @property
    def _tcp_observation_features(self) -> dict[str, type]:
        features = {key: float for key in TCP_KEYS}
        if self.config.recording_action_mode == "eef_relative":
            features.update({key: float for key in TCP_QUAT_KEYS})
        return features

    @property
    def _gripper_observation_features(self) -> dict[str, type]:
        if not self.config.use_gripper:
            return {}
        return {
            "gripper.pos": float,
            "gripper.object": int,
            "gripper.fault": int,
        }

    @property
    def _camera_features(self) -> dict[str, tuple]:
        features: dict[str, tuple] = {}
        for cam_name, cam_cfg in self.config.cameras.items():
            if getattr(cam_cfg, "use_rgb", True):
                features[cam_name] = (cam_cfg.height, cam_cfg.width, 3)
            if getattr(cam_cfg, "use_depth", False):
                features[f"{cam_name}_depth"] = (cam_cfg.height, cam_cfg.width, 1)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {
            **self._joint_observation_features,
            **self._tcp_observation_features,
            **self._gripper_observation_features,
            **self._camera_features,
        }

    @cached_property
    def action_features(self) -> dict[str, type]:
        keys = EEF_RELATIVE_KEYS if self.config.control_action_mode == "eef_relative" else TCP_DELTA_KEYS
        features = dict.fromkeys(keys, float)
        if self.config.use_gripper:
            features["gripper"] = float
        return features

    @cached_property
    def recording_action_features(self) -> dict[str, type]:
        """Saved dataset action schema; gamepad input stays in TCP Euler deltas."""
        if self.config.recording_action_mode == "eef_relative":
            features = {key: float for key in EEF_RELATIVE_KEYS}
            if self.config.use_gripper:
                features["gripper"] = float
            return features
        return self.action_features

    @property
    def is_connected(self) -> bool:
        arm_connected = self.rtde_receive is not None and (self._read_only or self.rtde_control is not None)
        cameras_connected = all(cam.is_connected for cam in self.cameras.values())
        gripper_connected = True if self.gripper is None else self.gripper.is_connected
        return arm_connected and cameras_connected and gripper_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True, *, read_only: bool = False) -> None:
        """Connect; read-only mode never uploads a control script or activates the gripper."""
        self.configure()
        self._read_only = read_only
        require_package("ur-rtde", extra="ur3_robotiq", import_name="rtde_receive")
        from rtde_receive import RTDEReceiveInterface

        logger.info("Connecting UR3 RTDE interfaces at %s", self.config.robot_ip)
        if not read_only:
            require_package("ur-rtde", extra="ur3_robotiq", import_name="rtde_control")
            from rtde_control import RTDEControlInterface

            self.rtde_control = RTDEControlInterface(self.config.robot_ip)
        self.rtde_receive = RTDEReceiveInterface(self.config.robot_ip)
        if not read_only and self.config.control_space == "force" and hasattr(self.rtde_control, "forceModeSetGainScaling"):
            self.rtde_control.forceModeSetGainScaling(self.config.force_gain_scaling)

        if self.gripper is not None:
            logger.info(
                "Connecting Robotiq 2F-140 USB-RS485 Modbus at %s",
                self.config.gripper_port_name,
            )
            activate_on_connect = self.gripper.activate_on_connect
            try:
                self.gripper.activate_on_connect = activate_on_connect and not read_only
                self.gripper.connect()
            finally:
                self.gripper.activate_on_connect = activate_on_connect

        for cam in self.cameras.values():
            cam.connect()

        self.configure()
        logger.info("%s connected.", self)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        logger.info("UR3 RTDE control does not require LeRobot motor calibration.")

    def configure(self) -> None:
        if self.config.control_action_mode not in {"tcp_delta", "eef_relative"}:
            raise ValueError("control_action_mode must be 'tcp_delta' or 'eef_relative'.")
        if self.config.control_action_mode == "eef_relative" and (
            self.config.control_space != "position" or self.config.reference_frame != "base"
        ):
            raise ValueError("EEF control requires position control_space and reference_frame=base.")
        if self.config.recording_action_mode not in {"tcp_delta", "eef_relative"}:
            raise ValueError("recording_action_mode must be 'tcp_delta' or 'eef_relative'.")
        if self.config.recording_action_mode == "eef_relative" and self.config.control_space != "position":
            raise ValueError("eef_relative recording requires position control_space.")
        if self.config.control_space not in {"position", "force"}:
            raise ValueError("control_space must be 'position' or 'force'.")
        if self.config.reference_frame not in {"base", "tcp"}:
            raise ValueError("reference_frame must be 'base' or 'tcp'.")
        if len(self.config.home_pose) != len(UR3_JOINT_NAMES):
            raise ValueError("home_pose must contain exactly 6 joint positions.")

    def _raise_or_log(self, message: str) -> None:
        if self.config.raise_exception:
            raise RuntimeError(message)
        logger.error(message)

    def _check_safety_state(self) -> None:
        if self.rtde_receive is None:
            return

        protective = False
        emergency = False
        if hasattr(self.rtde_receive, "isProtectiveStopped"):
            protective = bool(self.rtde_receive.isProtectiveStopped())
        if hasattr(self.rtde_receive, "isEmergencyStopped"):
            emergency = bool(self.rtde_receive.isEmergencyStopped())

        if protective or emergency:
            with suppress(Exception):
                self.rtde_control.servoStop()
            state = "protective stop" if protective else "emergency stop"
            self._raise_or_log(f"UR3 entered {state}; stopping control loop.")

    def _read_joint_positions(self) -> list[float]:
        q = self.rtde_receive.getActualQ()
        return [float(v) for v in q]

    def _read_tcp_pose(self) -> list[float]:
        pose = self.rtde_receive.getActualTCPPose()
        return [float(v) for v in pose]

    @staticmethod
    def _canonical_quaternion(rotation: R) -> list[float]:
        quaternion = rotation.as_quat()  # xyzw
        if quaternion[3] < 0:
            quaternion = -quaternion
        return quaternion.tolist()

    @staticmethod
    def _pose_to_transform(pose: list[float] | np.ndarray) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = R.from_rotvec(pose[3:]).as_matrix()
        transform[:3, 3] = np.array(pose[:3], dtype=float)
        return transform

    @staticmethod
    def _transform_to_pose(transform: np.ndarray) -> list[float]:
        return [
            *transform[:3, 3].tolist(),
            *R.from_matrix(transform[:3, :3]).as_rotvec().tolist(),
        ]

    def _clip_tcp_action(self, action: RobotAction) -> dict[str, float]:
        return {
            "delta_x": max(-self.config.max_tcp_delta, min(self.config.max_tcp_delta, float(action["delta_x"]))),
            "delta_y": max(-self.config.max_tcp_delta, min(self.config.max_tcp_delta, float(action["delta_y"]))),
            "delta_z": max(-self.config.max_tcp_delta, min(self.config.max_tcp_delta, float(action["delta_z"]))),
            "delta_rx": max(
                -self.config.max_rotation_delta,
                min(self.config.max_rotation_delta, float(action["delta_rx"])),
            ),
            "delta_ry": max(
                -self.config.max_rotation_delta,
                min(self.config.max_rotation_delta, float(action["delta_ry"])),
            ),
            "delta_rz": max(
                -self.config.max_rotation_delta,
                min(self.config.max_rotation_delta, float(action["delta_rz"])),
            ),
        }

    @staticmethod
    def _has_tcp_motion(action: dict[str, float]) -> bool:
        return any(abs(action[key]) > 0.0 for key in TCP_DELTA_KEYS)

    def _target_pose_from_tcp_action(
        self, action: dict[str, float], current_tcp_pose: list[float] | None = None
    ) -> list[float]:
        if current_tcp_pose is None:
            current_tcp_pose = self._read_tcp_pose()

        current_transform = self._pose_to_transform(current_tcp_pose)
        current_position = current_transform[:3, 3]
        current_rotation = current_transform[:3, :3]
        delta_position = np.array([action["delta_x"], action["delta_y"], action["delta_z"]], dtype=float)
        delta_rotation = R.from_euler(
            "xyz",
            [action["delta_rx"], action["delta_ry"], action["delta_rz"]],
        ).as_matrix()

        if self.config.reference_frame == "base":
            target_position = current_position + delta_position
            target_rotation = delta_rotation @ current_rotation
        elif self.config.reference_frame == "tcp":
            target_position = current_position + current_rotation @ delta_position
            target_rotation = current_rotation @ delta_rotation
        else:
            raise ValueError(f"Unsupported reference_frame: {self.config.reference_frame}")

        if self.config.min_tcp_z is not None:
            target_position[2] = max(float(self.config.min_tcp_z), float(target_position[2]))
        if self.config.max_tcp_z is not None:
            target_position[2] = min(float(self.config.max_tcp_z), float(target_position[2]))

        target_transform = np.eye(4)
        target_transform[:3, :3] = target_rotation
        target_transform[:3, 3] = target_position
        return self._transform_to_pose(target_transform)

    def _resolve_gripper_target(self, gripper_value: float) -> float:
        """把策略输出的 gripper 连续值解析为稳定的夹爪目标。"""
        target = max(0.0, min(1.0, float(gripper_value)))
        if not self.config.gripper_binary_control:
            return target

        # 使用滞回阈值：只有明显超过开/闭阈值才切换状态，中间区域保持上一次命令。
        # 这样 ACT 在 0.4~0.6 附近的回归抖动不会让夹爪在搬运阶段自动张开。
        if target >= self.config.gripper_close_threshold:
            return 1.0
        if target <= self.config.gripper_open_threshold:
            return 0.0
        if self._last_gripper_command is not None:
            return self._last_gripper_command
        return 0.0

    def _target_pose_from_eef_action(self, action: RobotAction) -> list[float]:
        """Apply base translation and a local quaternion, without an Euler-frame conversion."""
        if self.config.control_space != "position" or self.config.reference_frame != "base":
            raise ValueError("Relative EEF execution requires position control and reference_frame=base.")
        values = np.asarray([action[key] for key in EEF_RELATIVE_KEYS], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Relative EEF action contains a non-finite value.")
        quaternion_norm = np.linalg.norm(values[3:])
        if quaternion_norm < 1e-8:
            raise ValueError("Relative EEF action contains a zero quaternion.")
        rotation_delta = R.from_quat(values[3:] / quaternion_norm).as_rotvec()
        angle = np.linalg.norm(rotation_delta)
        if angle > self.config.max_rotation_delta:
            rotation_delta *= self.config.max_rotation_delta / angle
        current = self._read_tcp_pose()
        position = np.asarray(current[:3]) + np.clip(
            values[:3], -self.config.max_tcp_delta, self.config.max_tcp_delta
        )
        if self.config.min_tcp_z is not None:
            position[2] = max(position[2], self.config.min_tcp_z)
        if self.config.max_tcp_z is not None:
            position[2] = min(position[2], self.config.max_tcp_z)
        rotation = R.from_rotvec(current[3:]) * R.from_rotvec(rotation_delta)
        return [*position.tolist(), *rotation.as_rotvec().tolist()]

    def _force_target_from_tcp_action(
        self, action: dict[str, float], current_tcp_pose: list[float] | None = None
    ) -> list[float]:
        if current_tcp_pose is None:
            current_tcp_pose = self._read_tcp_pose()

        if self.config.hold_current_pose_on_idle and not self._has_tcp_motion(action):
            if self._force_hold_pose is None:
                self._force_hold_pose = list(current_tcp_pose)
            target_pose = list(self._force_hold_pose)
        else:
            self._force_hold_pose = None
            target_pose = self._target_pose_from_tcp_action(action, current_tcp_pose)

        current_speed = self.rtde_receive.getActualTCPSpeed()
        position_error = np.clip(
            np.array(target_pose[:3]) - np.array(current_tcp_pose[:3]),
            -self.config.force_pos_error_limit,
            self.config.force_pos_error_limit,
        )
        velocity_error = np.clip(
            -np.array(current_speed[:3]),
            -self.config.force_vel_limit,
            self.config.force_vel_limit,
        )
        force = self.config.force_kp * position_error + self.config.force_kd * velocity_error

        target_rotation = R.from_rotvec(target_pose[3:]).as_matrix()
        current_rotation = R.from_rotvec(current_tcp_pose[3:]).as_matrix()
        rotation_error = R.from_matrix(target_rotation @ current_rotation.T).as_rotvec()
        torque = (
            self.config.force_kp_rot * rotation_error - self.config.force_kd_rot * np.array(current_speed[3:])
        ) / self.config.control_frequency

        return [*force.tolist(), *torque.tolist()]

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        self._check_safety_state()
        joint_positions = self._read_joint_positions()
        tcp_pose = self._read_tcp_pose()

        obs: RobotObservation = {
            f"{joint}.pos": value
            for joint, value in zip(UR3_JOINT_NAMES, joint_positions, strict=True)
        }
        obs.update({key: value for key, value in zip(TCP_KEYS, tcp_pose, strict=True)})
        if self.config.recording_action_mode == "eef_relative":
            quaternion = self._canonical_quaternion(R.from_rotvec(tcp_pose[3:]))
            obs.update({key: value for key, value in zip(TCP_QUAT_KEYS, quaternion, strict=True)})

        if self.gripper is not None:
            now = time.monotonic()
            if now - self._last_gripper_observation_time >= self._gripper_observation_period_s:
                try:
                    # 夹爪状态读取限频，避免 Modbus 读操作阻塞 25Hz 机械臂遥操。
                    status = self.gripper.get_status()
                    self._last_gripper_status = {**status, "timestamp": time.monotonic()}
                    self._last_gripper_observation = {
                        "gripper.pos": int(status["gPO"]) / 255.0,
                        "gripper.object": int(status["gOBJ"]),
                        "gripper.fault": int(status["gFLT"]),
                    }
                    self._last_gripper_observation_time = now
                except RobotiqModbusError as exc:
                    logger.warning("读取 Robotiq Modbus 状态失败，继续使用上一次夹爪状态: %s", exc)
            obs.update(self._last_gripper_observation)

        for cam_name, cam in self.cameras.items():
            if getattr(self.config.cameras[cam_name], "use_rgb", True):
                obs[cam_name] = cam.read_latest(max_age_ms=self.config.camera_max_age_ms)
            if getattr(self.config.cameras[cam_name], "use_depth", False):
                obs[f"{cam_name}_depth"] = cam.read_latest_depth()

        return obs

    def get_cached_gripper_status(self) -> dict | None:
        """Return the last successful status read, without another Modbus transaction."""
        return None if self._last_gripper_status is None else dict(self._last_gripper_status)

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        if self._read_only:
            raise RuntimeError("Cannot send actions through a read-only UR3 connection.")
        self._check_safety_state()

        is_eef_action = any(key in action for key in EEF_RELATIVE_KEYS)
        required_keys = EEF_RELATIVE_KEYS if is_eef_action else TCP_DELTA_KEYS
        missing_tcp_keys = [key for key in required_keys if key not in action]
        if missing_tcp_keys:
            raise ValueError(f"UR3 TCP teleoperation action is missing keys: {missing_tcp_keys}")
        if is_eef_action and any(key in action for key in TCP_DELTA_KEYS):
            raise ValueError("Do not mix Euler TCP deltas and relative EEF quaternion actions.")
        if "gripper" in action and not np.isfinite(float(action["gripper"])):
            raise ValueError("Gripper action contains a non-finite value.")

        if is_eef_action:
            target_pose = self._target_pose_from_eef_action(action)
            sent_action: RobotAction = dict(action)
        else:
            tcp_action = self._clip_tcp_action(action)
            if not all(np.isfinite(value) for value in tcp_action.values()):
                raise ValueError("TCP action contains a non-finite value.")
            current_tcp_pose = self._read_tcp_pose()
            sent_action = dict(tcp_action)

        if self.config.control_space == "position":
            if not is_eef_action:
                target_pose = self._target_pose_from_tcp_action(tcp_action, current_tcp_pose)
            accepted = self.rtde_control.servoL(
                target_pose,
                self.config.tcp_velocity,
                self.config.tcp_acceleration,
                self.config.servo_time,
                self.config.servo_lookahead_time,
                self.config.servo_gain,
            )
            if self.config.recording_action_mode == "eef_relative" or is_eef_action:
                if accepted is False:
                    raise RuntimeError("UR3 servoL rejected the TCP target.")
                sent_action = {key: value for key, value in zip(TCP_TARGET_KEYS, target_pose, strict=True)}
        elif self.config.control_space == "force":
            force_target = self._force_target_from_tcp_action(tcp_action, current_tcp_pose)
            t_start = self.rtde_control.initPeriod()
            self.rtde_control.forceMode(
                self.config.force_mode_task_frame,
                self.config.force_mode_select_vector,
                force_target,
                self.config.force_mode_type,
                self.config.force_mode_limits,
            )
            self.rtde_control.waitPeriod(t_start)
        else:
            raise ValueError(f"Unsupported control_space: {self.config.control_space}")

        if self.gripper is not None and "gripper" in action:
            # 只有夹爪目标变化时才写 Modbus，避免每帧占用串口导致 teleop 降频或读状态超时。
            gripper_target = self._resolve_gripper_target(float(action["gripper"]))
            if self._last_gripper_command is None or abs(gripper_target - self._last_gripper_command) > 1e-6:
                sent_position = self.gripper.set_position(gripper_target)
                sent_action["gripper"] = sent_position
                self._last_gripper_command = gripper_target
                self._last_gripper_sent_position = sent_position
            else:
                sent_action["gripper"] = (
                    self._last_gripper_sent_position
                    if self._last_gripper_sent_position is not None else gripper_target
                )
        return sent_action

    def get_recorded_action(
        self, sent_action: RobotAction, observation: RobotObservation, teleop_action: RobotAction
    ) -> RobotAction:
        """Build a dataset action from the accepted target and the same frame's observation."""
        if self.config.recording_action_mode != "eef_relative":
            return teleop_action

        current_position = np.asarray([observation[key] for key in TCP_KEYS[:3]], dtype=float)
        current_rotation = R.from_quat([observation[key] for key in TCP_QUAT_KEYS])
        target_position = np.asarray([sent_action[key] for key in TCP_TARGET_KEYS[:3]], dtype=float)
        target_rotation = R.from_rotvec([sent_action[key] for key in TCP_TARGET_KEYS[3:]])

        position_delta = target_position - current_position
        if self.config.reference_frame == "tcp":
            position_delta = current_rotation.inv().apply(position_delta)
        rotation_delta = self._canonical_quaternion(current_rotation.inv() * target_rotation)
        values = [*position_delta.tolist(), *rotation_delta]
        recorded = {key: value for key, value in zip(EEF_RELATIVE_KEYS, values, strict=True)}
        if self.config.use_gripper:
            recorded["gripper"] = float(sent_action["gripper"])
        return recorded

    @check_if_not_connected
    def go_home(self) -> None:
        if self._read_only:
            raise RuntimeError("Cannot go home through a read-only UR3 connection.")
        self._check_safety_state()
        # 从实时遥操切到 moveJ 前，必须先停止当前 RTDE 控制模式。
        # 否则 UR 控制器会报“另一个线程已经控制机器人”。
        self._force_hold_pose = None
        if self.config.control_space == "force":
            with suppress(Exception):
                self.rtde_control.forceModeStop()
        else:
            with suppress(Exception):
                self.rtde_control.servoStop()
        time.sleep(0.1)

        accepted = self.rtde_control.moveJ(
            self.config.home_pose,
            self.config.max_joint_velocity,
            self.config.max_joint_acceleration,
        )
        if accepted is False:
            raise RuntimeError("UR3 moveJ failed while returning home.")

    def stop_motion(self) -> None:
        """Stop servo motion without moving the arm or changing the gripper target."""
        if self._read_only or self.rtde_control is None:
            return
        if self.config.control_space == "force":
            self.rtde_control.forceModeStop()
        self.rtde_control.servoStop()

    def disconnect(self) -> None:
        if self.rtde_control is not None:
            if self.config.control_space == "force":
                with suppress(Exception):
                    self.rtde_control.forceModeStop()
            with suppress(Exception):
                self.rtde_control.servoStop()
            with suppress(Exception):
                self.rtde_control.stopScript()
        for cam in self.cameras.values():
            if cam.is_connected:
                cam.disconnect()
        if self.gripper is not None and self.gripper.is_connected:
            self.gripper.disconnect()
        if self.rtde_receive is not None and hasattr(self.rtde_receive, "disconnect"):
            with suppress(Exception):
                self.rtde_receive.disconnect()
        self.rtde_control = None
        self.rtde_receive = None
        self._read_only = False
        logger.info("%s disconnected.", self)
