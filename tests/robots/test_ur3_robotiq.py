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

from unittest.mock import MagicMock

import pytest

from lerobot.robots import make_robot_from_config
from lerobot.robots.ur3_robotiq import UR3Robotiq, UR3RobotiqRobotConfig
from lerobot.robots.ur3_robotiq.robotiq_modbus import RobotiqModbusGripper


def _make_connected_robot() -> UR3Robotiq:
    cfg = UR3RobotiqRobotConfig(
        use_gripper=False,
        max_joint_delta=0.03,
        max_joint_velocity=10.0,
        max_joint_acceleration=100.0,
    )
    robot = UR3Robotiq(cfg)
    robot.rtde_control = MagicMock()
    robot.rtde_receive = MagicMock()
    robot.rtde_receive.getActualQ.return_value = [0.0, -1.57, 1.0, -1.0, 0.0, 0.0]
    robot.rtde_receive.getActualTCPPose.return_value = [0.4, 0.0, 0.2, 0.0, 3.14, 0.0]
    robot.rtde_receive.isProtectiveStopped.return_value = False
    robot.rtde_receive.isEmergencyStopped.return_value = False
    robot.rtde_control.getForwardKinematics.return_value = [0.4, 0.0, 0.2, 0.0, 3.14, 0.0]
    return robot


def test_make_robot_from_config_creates_ur3_robotiq():
    robot = make_robot_from_config(UR3RobotiqRobotConfig(use_gripper=False))
    assert isinstance(robot, UR3Robotiq)


def test_gripper_config_uses_usb_rs485_modbus_defaults():
    robot = UR3Robotiq(UR3RobotiqRobotConfig(use_gripper=True))

    assert isinstance(robot.gripper, RobotiqModbusGripper)
    assert robot.gripper.port == "/dev/robotiq_gripper"
    assert robot.gripper.baudrate == 115200
    assert robot.gripper.slave_id == 9


def test_gripper_connect_reports_missing_usb_rs485_device():
    gripper = RobotiqModbusGripper(port="/dev/definitely_missing_robotiq_gripper")

    with pytest.raises(FileNotFoundError, match="Robotiq USB-RS485 device not found"):
        gripper.connect()


def test_features_are_delta_actions_and_rad_observations():
    robot = UR3Robotiq(UR3RobotiqRobotConfig(use_gripper=True))
    assert set(robot.action_features) == {
        "delta_x",
        "delta_y",
        "delta_z",
        "delta_rx",
        "delta_ry",
        "delta_rz",
        "gripper",
    }
    assert "shoulder_pan.pos" in robot.observation_features
    assert "tcp.x" in robot.observation_features
    assert "gripper.object" in robot.observation_features


def test_get_observation_reads_rtde_state():
    robot = _make_connected_robot()
    obs = robot.get_observation()
    assert obs["shoulder_pan.pos"] == pytest.approx(0.0)
    assert obs["shoulder_lift.pos"] == pytest.approx(-1.57)
    assert obs["tcp.x"] == pytest.approx(0.4)


def test_send_action_uses_servol_for_tcp_position_control():
    robot = _make_connected_robot()
    sent = robot.send_action(
        {
            "delta_x": 0.01,
            "delta_y": -0.01,
            "delta_z": 0.005,
            "delta_rx": 0.0,
            "delta_ry": 0.0,
            "delta_rz": 0.0,
        }
    )

    assert sent["delta_x"] == pytest.approx(0.01)
    assert sent["delta_y"] == pytest.approx(-0.01)
    robot.rtde_control.servoL.assert_called_once()
    target_pose = robot.rtde_control.servoL.call_args.args[0]
    assert target_pose[:3] == pytest.approx([0.41, -0.01, 0.205])


def test_send_action_uses_force_mode_for_tcp_force_control():
    robot = _make_connected_robot()
    robot.config.control_space = "force"
    robot.rtde_receive.getActualTCPSpeed.return_value = [0.0] * 6

    robot.send_action(
        {
            "delta_x": 0.001,
            "delta_y": 0.0,
            "delta_z": 0.0,
            "delta_rx": 0.0,
            "delta_ry": 0.0,
            "delta_rz": 0.0,
        }
    )

    robot.rtde_control.forceMode.assert_called_once()
