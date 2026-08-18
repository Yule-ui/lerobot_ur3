# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
import sys
from typing import Any

from lerobot.lerobot_types import RobotAction
from lerobot.utils.decorators import check_if_not_connected

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .configuration_gamepad import GamepadTeleopConfig

TCP_DELTA_KEYS = ["delta_x", "delta_y", "delta_z", "delta_rx", "delta_ry", "delta_rz"]
logger = logging.getLogger(__name__)


class GamepadTeleop(Teleoperator):
    """
    Teleop class to use gamepad inputs for control.
    """

    config_class = GamepadTeleopConfig
    name = "gamepad"

    def __init__(self, config: GamepadTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type

        self.gamepad = None
        self._gripper_position = config.gripper_open

        self.hidapi_fallback = config.hidapi_fallback
        if sys.platform == "darwin" and not self.hidapi_fallback:
            logger.warning(
                "On macOS, pygame may not reliably detect input from some controllers. "
                "If you experience issues, set `hidapi_fallback=true`."
            )

    @property
    def action_features(self) -> dict:
        if self.config.use_gripper:
            return {
                "dtype": "float32",
                "shape": (7,),
                "names": {
                    "delta_x": 0,
                    "delta_y": 1,
                    "delta_z": 2,
                    "delta_rx": 3,
                    "delta_ry": 4,
                    "delta_rz": 5,
                    "gripper": 6,
                },
            }
        else:
            return {
                "dtype": "float32",
                "shape": (6,),
                "names": {
                    "delta_x": 0,
                    "delta_y": 1,
                    "delta_z": 2,
                    "delta_rx": 3,
                    "delta_ry": 4,
                    "delta_rz": 5,
                },
            }

    @property
    def feedback_features(self) -> dict:
        return {}

    def connect(self) -> None:
        if self.hidapi_fallback:
            from .gamepad_utils import GamepadControllerHID as Gamepad
        else:
            from .gamepad_utils import GamepadController as Gamepad

        self.gamepad = Gamepad(
            x_step_size=self.config.position_delta * self.config.speed_scale,
            y_step_size=self.config.position_delta * self.config.speed_scale,
            z_step_size=self.config.position_delta * self.config.speed_scale,
            rotation_step_size=self.config.rotation_delta * self.config.speed_scale,
            deadzone=self.config.deadzone,
            enable_button=self.config.enable_button,
            pause_button=self.config.pause_button,
            home_button=self.config.home_button,
            end_episode_button=self.config.end_episode_button,
            rerecord_episode_button=self.config.rerecord_episode_button,
            stop_recording_button=self.config.stop_recording_button,
            right_stick_x_axis=self.config.right_stick_x_axis,
            right_stick_y_axis=self.config.right_stick_y_axis,
            left_trigger_axis=self.config.left_trigger_axis,
            right_trigger_axis=self.config.right_trigger_axis,
            trigger_threshold=self.config.trigger_threshold,
        )
        self.gamepad.start()

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        # Update the controller to get fresh inputs
        self.gamepad.update()

        # Get movement deltas from the controller
        delta_x, delta_y, delta_z, delta_rx, delta_ry, delta_rz = self.gamepad.get_deltas()

        action_dict = {
            "delta_x": float(delta_x),
            "delta_y": float(delta_y),
            "delta_z": float(delta_z),
            "delta_rx": float(delta_rx),
            "delta_ry": float(delta_ry),
            "delta_rz": float(delta_rz),
        }

        if self.config.use_gripper:
            gripper_command = self.gamepad.gripper_command()
            if gripper_command == "open":
                self._gripper_position = self.config.gripper_open
            elif gripper_command == "close":
                self._gripper_position = self.config.gripper_closed
            action_dict["gripper"] = float(self._gripper_position)

        return action_dict

    def get_teleop_events(self) -> dict[str, Any]:
        """
        Get extra control events from the gamepad such as intervention status,
        episode termination, success indicators, etc.

        Returns:
            Dictionary containing:
                - is_intervention: bool - Whether human is currently intervening
                - terminate_episode: bool - Whether to terminate the current episode
                - success: bool - Whether the episode was successful
                - rerecord_episode: bool - Whether to rerecord the episode
        """
        if self.gamepad is None:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
                TeleopEvents.GO_HOME: False,
                TeleopEvents.END_EPISODE: False,
                TeleopEvents.STOP_RECORDING: False,
            }

        # Update gamepad state to get fresh inputs
        self.gamepad.update()

        # Check if intervention is active
        is_intervention = self.gamepad.should_intervene()

        # Get episode end status
        episode_end_status = self.gamepad.get_episode_end_status()
        terminate_episode = episode_end_status in [
            TeleopEvents.RERECORD_EPISODE,
            TeleopEvents.FAILURE,
        ]
        success = episode_end_status == TeleopEvents.SUCCESS
        rerecord_episode = (
            episode_end_status == TeleopEvents.RERECORD_EPISODE
            or self.gamepad.consume_rerecord_episode_command()
        )
        go_home = self.gamepad.consume_go_home_command()
        end_episode = self.gamepad.consume_end_episode_command()
        stop_recording = self.gamepad.consume_stop_recording_command()

        return {
            TeleopEvents.IS_INTERVENTION: is_intervention,
            TeleopEvents.TERMINATE_EPISODE: terminate_episode,
            TeleopEvents.SUCCESS: success,
            TeleopEvents.RERECORD_EPISODE: rerecord_episode,
            TeleopEvents.GO_HOME: go_home,
            TeleopEvents.END_EPISODE: end_episode,
            TeleopEvents.STOP_RECORDING: stop_recording,
        }

    def disconnect(self) -> None:
        """Disconnect from the gamepad."""
        if self.gamepad is not None:
            self.gamepad.stop()
            self.gamepad = None

    @property
    def is_connected(self) -> bool:
        """Check if gamepad is connected."""
        return self.gamepad is not None

    def calibrate(self) -> None:
        """Calibrate the gamepad."""
        # No calibration needed for gamepad
        pass

    def is_calibrated(self) -> bool:
        """Check if gamepad is calibrated."""
        # Gamepad doesn't require calibration
        return True

    def configure(self) -> None:
        """Configure the gamepad."""
        # No additional configuration needed
        pass

    def send_feedback(self, feedback: dict) -> None:
        """Send feedback to the gamepad."""
        # Gamepad doesn't support feedback
        pass
