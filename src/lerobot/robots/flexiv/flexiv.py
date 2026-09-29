"""Flexiv RDK 4 Cartesian robot adapter.

RDK represents a pose as ``[x, y, z, qw, qx, qy, qz]``.  Cartesian actions
are incremental translations and TCP-frame rotations, suitable for a gamepad
as well as the three-axis keyboard teleoperator.
"""

import logging
import time
from typing import Any

import numpy as np

from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..robot import Robot
from .config_flexiv import FlexivRobotConfig
from .zerg_gripper import ZergGlobalVariableGripper

logger = logging.getLogger(__name__)

TCP_KEYS = ["tcp.x", "tcp.y", "tcp.z", "tcp.qw", "tcp.qx", "tcp.qy", "tcp.qz"]
JOINT_KEYS = [f"joint_{index}.pos" for index in range(7)]
TRANSLATION_KEYS = ["delta_x", "delta_y", "delta_z"]
ROTATION_KEYS = ["delta_rx", "delta_ry", "delta_rz"]
ACTION_KEYS = [*TRANSLATION_KEYS, *ROTATION_KEYS]


class FlexivRobot(Robot):
    """A Flexiv arm commanded in non-real-time Cartesian motion-force mode."""

    config_class = FlexivRobotConfig
    name = "flexiv"

    def __init__(self, config: FlexivRobotConfig):
        super().__init__(config)
        self.config = config
        self.rdk: Any | None = None
        self._robot: Any | None = None
        self.gripper: Any | None = None
        self._last_gripper_command: float | None = None

    @property
    def observation_features(self) -> dict[str, type]:
        gripper_features = (
            (
                {"gripper.width": float, "gripper.force": float, "gripper.is_moving": bool}
                if self.config.gripper_backend == "flexiv_gn01"
                else {
                    "gripper.init": int,
                    "gripper.motor": int,
                    "gripper.state": int,
                    "gripper.result": int,
                    "gripper.pos_hi": int,
                    "gripper.pos_lo": int,
                }
            )
            if self.config.use_gripper
            else {}
        )
        return {**dict.fromkeys(JOINT_KEYS, float), **dict.fromkeys(TCP_KEYS, float), **gripper_features}

    @property
    def action_features(self) -> dict[str, type]:
        features = dict.fromkeys(ACTION_KEYS, float)
        if self.config.use_gripper:
            features["gripper"] = float
        return features

    @property
    def is_connected(self) -> bool:
        return self._robot is not None and bool(self._robot.connected())

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        logger.info("Flexiv calibration is managed by the robot controller.")

    def configure(self) -> None:
        if not self.config.robot_sn:
            raise ValueError("robot_sn is required (Flexiv RDK 4 uses the robot serial number).")
        if min(
            self.config.cartesian_step_m,
            self.config.max_cartesian_delta_m,
            self.config.angular_step_rad,
            self.config.max_angular_delta_rad,
        ) <= 0:
            raise ValueError("Cartesian translation and angular step/limit values must be positive.")
        if self.config.zero_ft_sensor_timeout_s <= 0:
            raise ValueError("zero_ft_sensor_timeout_s must be positive.")
        if (
            self.config.use_gripper
            and self.config.gripper_backend == "flexiv_gn01"
            and not self.config.gripper_name
        ):
            raise ValueError("gripper_name is required when use_gripper is enabled.")
        if self.config.gripper_backend not in {"flexiv_gn01", "zerg_global_variables"}:
            raise ValueError("gripper_backend must be 'flexiv_gn01' or 'zerg_global_variables'.")
        if self.config.zerg_command_timeout_s <= 0 or self.config.zerg_poll_period_s <= 0:
            raise ValueError("zerg_command_timeout_s and zerg_poll_period_s must be positive.")
        bounds = (self.config.workspace_min, self.config.workspace_max)
        if any(bound is not None and len(bound) != 3 for bound in bounds):
            raise ValueError("workspace_min and workspace_max must each contain [x, y, z].")
        if (self.config.workspace_min is None) != (self.config.workspace_max is None):
            raise ValueError("Set both workspace_min and workspace_max, or neither.")
        if self.config.workspace_min is None and not self.config.allow_unbounded_workspace:
            raise ValueError(
                "Set workspace_min/workspace_max in the WORLD frame before teleoperation, "
                "or explicitly set allow_unbounded_workspace=true."
            )
        if self.config.workspace_min is not None and any(
            low >= high for low, high in zip(self.config.workspace_min, self.config.workspace_max, strict=True)
        ):
            raise ValueError("Each workspace_min component must be smaller than workspace_max.")

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.configure()
        try:
            import flexivrdk
        except ImportError as exc:
            raise ImportError(
                "Flexiv RDK Python package 'flexivrdk' is required. Activate the conda environment "
                "where Flexiv RDK 4 is installed before running lerobot-teleoperate."
            ) from exc

        self.rdk = flexivrdk
        self._robot = flexivrdk.Robot(self.config.robot_sn, self.config.network_interface_whitelist)
        if self._robot.fault():
            if not self.config.auto_clear_fault:
                self._robot = None
                raise RuntimeError("Flexiv reports a fault. Clear and investigate it before teleoperation.")
            if not self._robot.ClearFault():
                self._robot = None
                raise RuntimeError("Unable to clear Flexiv fault.")

        self._robot.Enable()
        deadline = time.monotonic() + self.config.enable_timeout_s
        last_status = None
        while not self._robot.operational():
            status = self._robot.operational_status()
            if status != last_status:
                logger.info("Waiting for Flexiv to become operational: %s", status)
                last_status = status
            if time.monotonic() >= deadline:
                self.disconnect()
                raise TimeoutError(
                    "Flexiv did not become operational before enable_timeout_s expired "
                    f"(last status: {status})."
                )
            time.sleep(0.05)
        if self.config.use_gripper:
            if self.config.gripper_backend == "flexiv_gn01":
                self.gripper = flexivrdk.Gripper(self._robot)
                # Enable verifies that the requested device is configured and reachable
                # through the robot tool connector; it does not move the fingers.
                self.gripper.Enable(self.config.gripper_name)
                params = self.gripper.params()
                logger.info(
                    "Enabled Flexiv gripper '%s' (width %.3f..%.3f m).",
                    params.name,
                    params.min_width,
                    params.max_width,
                )
            else:
                self.gripper = ZergGlobalVariableGripper(
                    self._robot,
                    self.config.zerg_command_timeout_s,
                    self.config.zerg_poll_period_s,
                )
                state = self.gripper.get_state()
                logger.info(
                    "Connected to Z-ERG Parallel Program (init=%s motor=%s state=%s result=%s).",
                    state["zerg_init"],
                    state["zerg_motor"],
                    state["zerg_state"],
                    state["zerg_result"],
                )
        if self.config.zero_ft_sensor_on_connect:
            self._zero_ft_sensor()
        self._robot.SwitchMode(flexivrdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        logger.info("%s connected in NRT_CARTESIAN_MOTION_FORCE mode.", self)

    def _zero_ft_sensor(self) -> None:
        """Zero the F/T sensor required by Flexiv Cartesian motion-force mode."""
        if self._robot is None or self.rdk is None:
            raise RuntimeError("Flexiv is not connected.")
        logger.warning("Zeroing Flexiv F/T sensor: keep the gripper and TCP completely contact-free.")
        self._robot.SwitchMode(self.rdk.Mode.NRT_PRIMITIVE_EXECUTION)
        self._robot.ExecutePrimitive("ZeroFTSensor", {})
        deadline = time.monotonic() + self.config.zero_ft_sensor_timeout_s
        while not bool(self._robot.primitive_states().get("terminated", 0)):
            if time.monotonic() >= deadline:
                raise TimeoutError("Flexiv ZeroFTSensor did not finish before zero_ft_sensor_timeout_s expired.")
            time.sleep(0.05)
        logger.info("Flexiv F/T sensor zeroing complete.")

    def _read_state(self) -> Any:
        if self._robot is None:
            raise RuntimeError("Flexiv is not connected.")
        if self._robot.fault():
            raise RuntimeError("Flexiv entered a fault state; command transmission has stopped.")
        return self._robot.states()

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        state = self._read_state()
        tcp_pose = [float(value) for value in state.tcp_pose]
        joints = [float(value) for value in state.q]
        if len(tcp_pose) != 7:
            raise RuntimeError(f"RDK returned an invalid TCP pose of length {len(tcp_pose)}.")
        observation: RobotObservation = {
            **{key: value for key, value in zip(JOINT_KEYS, joints, strict=False)},
            **{key: value for key, value in zip(TCP_KEYS, tcp_pose, strict=True)},
        }
        if self.gripper is not None:
            if self.config.gripper_backend == "flexiv_gn01":
                gripper_state = self.gripper.states()
                observation.update(
                    {
                        "gripper.width": float(gripper_state.width),
                        "gripper.force": float(gripper_state.force),
                        "gripper.is_moving": bool(gripper_state.is_moving),
                    }
                )
            else:
                gripper_state = self.gripper.get_state()
                observation.update(
                    {
                        "gripper.init": int(gripper_state["zerg_init"]),
                        "gripper.motor": int(gripper_state["zerg_motor"]),
                        "gripper.state": int(gripper_state["zerg_state"]),
                        "gripper.result": int(gripper_state["zerg_result"]),
                        "gripper.pos_hi": int(gripper_state["zerg_pos_hi"]),
                        "gripper.pos_lo": int(gripper_state["zerg_pos_lo"]),
                    }
                )
        return observation

    def _send_gripper_action(self, value: float) -> float:
        """Map LeRobot's 0/1/2 gripper event to close/hold/open respectively."""
        if self.gripper is None or value == 1.0:
            return value
        command = 0.0 if value < 1.0 else 2.0
        if command == self._last_gripper_command:
            return command
        if self.config.gripper_backend == "zerg_global_variables":
            if command == 0.0:
                self.gripper.close()
            else:
                self.gripper.open()
            self._last_gripper_command = command
            return command
        params = self.gripper.params()
        width = params.min_width if command == 0.0 else params.max_width
        velocity = float(np.clip(self.config.gripper_velocity_m_s, params.min_vel, params.max_vel))
        force = float(np.clip(self.config.gripper_force_n, params.min_force, params.max_force))
        self.gripper.Move(width, velocity, force)
        self._last_gripper_command = command
        return command

    @staticmethod
    def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return the Hamilton product of two scalar-first quaternions."""
        lw, lx, ly, lz = left
        rw, rx, ry, rz = right
        return np.array(
            [
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ]
        )

    @classmethod
    def _apply_tcp_rotation(cls, pose: np.ndarray, rotation_vector: np.ndarray) -> None:
        """Apply a small TCP-frame rotation vector to an RDK pose in-place."""
        angle = float(np.linalg.norm(rotation_vector))
        if angle == 0.0:
            return
        axis = rotation_vector / angle
        half_angle = angle / 2.0
        delta_quaternion = np.array([np.cos(half_angle), *(axis * np.sin(half_angle))])
        orientation = cls._quaternion_multiply(pose[3:], delta_quaternion)
        pose[3:] = orientation / np.linalg.norm(orientation)

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        # Rotation is optional so that keyboard_ee remains compatible.
        missing = [key for key in TRANSLATION_KEYS if key not in action]
        if missing:
            raise ValueError(f"Flexiv Cartesian action is missing keys: {missing}")
        state = self._read_state()
        current_pose = np.asarray(state.tcp_pose, dtype=float)
        if current_pose.shape != (7,):
            raise RuntimeError(f"RDK returned an invalid TCP pose shape: {current_pose.shape}.")

        raw_delta = np.asarray([float(action[key]) for key in TRANSLATION_KEYS]) * self.config.cartesian_step_m
        delta = np.clip(raw_delta, -self.config.max_cartesian_delta_m, self.config.max_cartesian_delta_m)
        target_pose = current_pose.copy()
        target_pose[:3] += delta
        if self.config.workspace_min is not None:
            target_pose[:3] = np.clip(target_pose[:3], self.config.workspace_min, self.config.workspace_max)
        raw_rotation = np.asarray([float(action.get(key, 0.0)) for key in ROTATION_KEYS]) * self.config.angular_step_rad
        rotation = np.clip(raw_rotation, -self.config.max_angular_delta_rad, self.config.max_angular_delta_rad)
        self._apply_tcp_rotation(target_pose, rotation)

        self._robot.SendCartesianMotionForce(
            target_pose.tolist(),
            [0.0] * 6,
            [0.0] * 6,
            self.config.max_linear_vel,
            self.config.max_angular_vel,
            self.config.max_linear_acc,
            self.config.max_angular_acc,
        )
        sent_action: RobotAction = {
            **{key: float(value) for key, value in zip(TRANSLATION_KEYS, delta, strict=True)},
            **{key: float(value) for key, value in zip(ROTATION_KEYS, rotation, strict=True)},
        }
        if self.config.use_gripper and "gripper" in action:
            sent_action["gripper"] = self._send_gripper_action(float(action["gripper"]))
        return sent_action

    def disconnect(self) -> None:
        if self._robot is not None:
            if self.gripper is not None and self.config.gripper_backend == "flexiv_gn01":
                try:
                    self.gripper.Stop()
                except Exception as exc:  # nosec B110 - cleanup must not mask a prior control failure
                    logger.warning("Unable to stop Flexiv gripper during disconnect: %s", exc)
            try:
                if self._robot.connected():
                    self._robot.Stop()
            except Exception as exc:  # nosec B110 - cleanup must not mask a prior control failure
                logger.warning("Unable to stop Flexiv during disconnect: %s", exc)
        self._robot = None
        self.rdk = None
        self.gripper = None
        self._last_gripper_command = None
