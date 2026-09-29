#!/usr/bin/env python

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
from typing import TYPE_CHECKING

from lerobot.utils.import_utils import _hidapi_available, _pygame_available, require_package
from lerobot.utils.keyboard_input import pynput_can_capture

from ..utils import TeleopEvents

if TYPE_CHECKING or _pygame_available:
    import pygame
else:
    pygame = None  # type: ignore[assignment]

if TYPE_CHECKING or _hidapi_available:
    import hid
else:
    hid = None  # type: ignore[assignment]


class InputController:
    """Base class for input controllers that generate motion deltas."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        """
        Initialize the controller.

        Args:
            x_step_size: Base movement step size in meters
            y_step_size: Base movement step size in meters
            z_step_size: Base movement step size in meters
        """
        self.x_step_size = x_step_size
        self.y_step_size = y_step_size
        self.z_step_size = z_step_size
        self.running = True
        self.episode_end_status = None  # None, "success", or "failure"
        self.intervention_flag = False
        self.open_gripper_command = False
        self.close_gripper_command = False
        self.go_home_command = False
        self.end_episode_command = False
        self.rerecord_episode_command = False
        self.stop_recording_command = False

    def start(self):
        """Start the controller and initialize resources."""
        pass

    def stop(self):
        """Stop the controller and release resources."""
        pass

    def get_deltas(self):
        """Get the current movement deltas (dx, dy, dz) in meters."""
        return 0.0, 0.0, 0.0

    def update(self):
        """Update controller state - call this once per frame."""
        pass

    def __enter__(self):
        """Support for use in 'with' statements."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensure resources are released when exiting 'with' block."""
        self.stop()

    def get_episode_end_status(self):
        """
        Get the current episode end status.

        Returns:
            None if episode should continue, "success" or "failure" otherwise
        """
        status = self.episode_end_status
        self.episode_end_status = None  # Reset after reading
        return status

    def should_intervene(self):
        """Return True if intervention flag was set."""
        return self.intervention_flag

    def gripper_command(self):
        """Return the current gripper command."""
        if self.open_gripper_command == self.close_gripper_command:
            return "stay"
        elif self.open_gripper_command:
            return "open"
        elif self.close_gripper_command:
            return "close"

    def consume_go_home_command(self) -> bool:
        """Return and clear the one-shot home command."""
        command = self.go_home_command
        self.go_home_command = False
        return command

    def consume_end_episode_command(self) -> bool:
        """Return and clear the one-shot end-episode command."""
        command = self.end_episode_command
        self.end_episode_command = False
        return command

    def consume_rerecord_episode_command(self) -> bool:
        """Return and clear the one-shot rerecord-episode command."""
        command = self.rerecord_episode_command
        self.rerecord_episode_command = False
        return command

    def consume_stop_recording_command(self) -> bool:
        """Return and clear the one-shot stop-recording command."""
        command = self.stop_recording_command
        self.stop_recording_command = False
        return command


class KeyboardController(InputController):
    """Generate motion deltas from keyboard input."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.key_states = {
            "forward_x": False,
            "backward_x": False,
            "forward_y": False,
            "backward_y": False,
            "forward_z": False,
            "backward_z": False,
            "quit": False,
            "success": False,
            "failure": False,
        }
        self.listener = None

    def start(self):
        """Start the keyboard listener."""
        if not pynput_can_capture():
            logging.warning(
                "Keyboard control is unavailable in this environment. pynput cannot capture keys "
                "on Wayland or headless machines, or on macOS without Accessibility / Input "
                "Monitoring permission. Keyboard motion will be inactive."
            )
            self.running = False
            return

        from pynput import keyboard

        def on_press(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = True
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = True
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = True
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = True
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = True
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = True
                elif key == keyboard.Key.esc:
                    self.key_states["quit"] = True
                    self.running = False
                    return False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = True
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = True
                    self.episode_end_status = TeleopEvents.FAILURE
            except AttributeError:
                pass

        def on_release(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = False
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = False
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = False
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = False
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = False
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = False
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = False
            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

        print("Keyboard controls:")
        print("  Arrow keys: Move in X-Y plane")
        print("  Shift and Shift_R: Move in Z axis")
        print("  Enter: End episode with SUCCESS")
        print("  Backspace: End episode with FAILURE")
        print("  ESC: Exit")

    def stop(self):
        """Stop the keyboard listener."""
        if self.listener and self.listener.is_alive():
            self.listener.stop()

    def get_deltas(self):
        """Get the current movement deltas from keyboard state."""
        delta_x = delta_y = delta_z = 0.0

        if self.key_states["forward_x"]:
            delta_x += self.x_step_size
        if self.key_states["backward_x"]:
            delta_x -= self.x_step_size
        if self.key_states["forward_y"]:
            delta_y += self.y_step_size
        if self.key_states["backward_y"]:
            delta_y -= self.y_step_size
        if self.key_states["forward_z"]:
            delta_z += self.z_step_size
        if self.key_states["backward_z"]:
            delta_z -= self.z_step_size

        return delta_x, delta_y, delta_z


class GamepadController(InputController):
    """Generate motion deltas from gamepad input."""

    def __init__(
        self,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        rotation_step_size=0.01,
        invert_xy_and_rotation=False,
        deadzone=0.1,
        enable_button=5,
        pause_button=4,
        home_button=3,
        enable_home_command=True,
        end_episode_button=0,
        rerecord_episode_button=2,
        stop_recording_button=1,
        right_stick_x_axis=3,
        right_stick_y_axis=4,
        left_trigger_axis=2,
        right_trigger_axis=5,
        trigger_threshold=0.5,
    ):
        require_package("pygame", extra="gamepad")
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.rotation_step_size = rotation_step_size
        self.invert_xy_and_rotation = invert_xy_and_rotation
        self.deadzone = deadzone
        self.enable_button = enable_button
        self.pause_button = pause_button
        self.home_button = home_button
        self.enable_home_command = enable_home_command
        self.end_episode_button = end_episode_button
        self.rerecord_episode_button = rerecord_episode_button
        self.stop_recording_button = stop_recording_button
        self.right_stick_x_axis = right_stick_x_axis
        self.right_stick_y_axis = right_stick_y_axis
        self.left_trigger_axis = left_trigger_axis
        self.right_trigger_axis = right_trigger_axis
        self.trigger_threshold = trigger_threshold
        self.joystick = None
        self.intervention_flag = False

    def start(self):
        """Initialize pygame and the gamepad."""
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            logging.error("No gamepad detected. Please connect a gamepad and try again.")
            self.running = False
            return

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        logging.info(f"已初始化手柄: {self.joystick.get_name()}")

        print("Xbox 手柄控制说明:")
        print("  左摇杆 X 轴 左/右: TCP X 方向平移")
        print("  左摇杆 Y 轴 上/下: TCP Y 方向平移")
        print("  右摇杆 Y 轴 上/下: TCP Z 方向平移")
        print("  RB + 左摇杆 X 轴 左/右: 绕 TCP Z 轴旋转")
        print("  LB + 右摇杆 X 轴 左/右: 绕 TCP X 轴旋转")
        print("  LB + 右摇杆 Y 轴 上/下: 绕 TCP Y 轴旋转")
        print("  RT: 闭合夹爪")
        print("  LT: 打开夹爪")
        print("  Y: 回到 home_pose")
        print("  A: 录制时提前结束当前 episode")
        print("  X: 录制时放弃并重录当前 episode")
        print("  B: 录制时停止整个录制任务")

    def stop(self):
        """Clean up pygame resources."""
        if pygame.joystick.get_init():
            if self.joystick:
                self.joystick.quit()
            pygame.joystick.quit()
        pygame.quit()

    def update(self):
        """Process pygame events to get fresh gamepad readings."""
        for event in pygame.event.get():
            if (
                event.type == pygame.JOYBUTTONDOWN
                and self.enable_home_command
                and event.button == self.home_button
            ):
                self.go_home_command = True
            elif event.type == pygame.JOYBUTTONDOWN and event.button == self.end_episode_button:
                self.end_episode_command = True
            elif event.type == pygame.JOYBUTTONDOWN and event.button == self.rerecord_episode_button:
                self.rerecord_episode_command = True
            elif event.type == pygame.JOYBUTTONDOWN and event.button == self.stop_recording_button:
                self.stop_recording_command = True
        self._update_continuous_button_state()

    def _axis(self, axis: int) -> float:
        if self.joystick is None or axis >= self.joystick.get_numaxes():
            return 0.0
        value = float(self.joystick.get_axis(axis))
        return 0.0 if abs(value) < self.deadzone else value

    def _button(self, button: int) -> bool:
        if self.joystick is None or button >= self.joystick.get_numbuttons():
            return False
        return bool(self.joystick.get_button(button))

    def _trigger_value(self, axis: int) -> float:
        if self.joystick is None or axis >= self.joystick.get_numaxes():
            return 0.0
        # Xbox trigger 在 pygame 中通常是 -1.0 表示松开，+1.0 表示完全按下。
        # Xbox triggers are usually reported as -1.0 released, +1.0 pressed.
        raw = float(self.joystick.get_axis(axis))
        return (raw + 1.0) / 2.0

    def _update_continuous_button_state(self) -> None:
        if self.joystick is None:
            return
        left_x = self._axis(0)
        left_y = self._axis(1)
        right_x = self._axis(self.right_stick_x_axis)
        right_y = self._axis(self.right_stick_y_axis)

        # 任意摇杆、RB/LB 修饰键或扳机输入都视为人工接管。
        self.intervention_flag = any(
            [
                abs(left_x) > 0.0,
                abs(left_y) > 0.0,
                abs(right_x) > 0.0,
                abs(right_y) > 0.0,
                self._button(self.enable_button),
                self._button(self.pause_button),
                self._trigger_value(self.left_trigger_axis) > self.trigger_threshold,
                self._trigger_value(self.right_trigger_axis) > self.trigger_threshold,
            ]
        )

        # RT 闭合夹爪，LT 打开夹爪；不再要求按住 RB。
        self.close_gripper_command = self._trigger_value(self.right_trigger_axis) > self.trigger_threshold
        self.open_gripper_command = self._trigger_value(self.left_trigger_axis) > self.trigger_threshold

    def get_deltas(self):
        """Get the current movement deltas from gamepad state."""
        try:
            left_x = self._axis(0)
            left_y = self._axis(1)
            right_x = self._axis(self.right_stick_x_axis)
            right_y = self._axis(self.right_stick_y_axis)
            rb_pressed = self._button(self.enable_button)
            lb_pressed = self._button(self.pause_button)

            direction = -1.0 if self.invert_xy_and_rotation else 1.0
            delta_y = left_y * self.y_step_size * direction

            delta_x = 0.0 if rb_pressed else -left_x * self.x_step_size * direction
            delta_rz = -left_x * self.rotation_step_size * direction if rb_pressed else 0.0

            # 右摇杆 Y 轴默认控制 TCP Z；按住 LB 且右摇杆 Y 有输入时切换成绕 TCP Y 轴旋转。
            rotation_y_mode = lb_pressed and abs(right_y) > 0.0
            delta_z = 0.0 if rotation_y_mode else -right_y * self.z_step_size
            delta_ry = right_y * self.rotation_step_size * direction if rotation_y_mode else 0.0

            # 按住 LB 且右摇杆 X 有输入时，右摇杆 X 轴控制绕 TCP X 轴旋转；未按 LB 时右摇杆 X 轴不输出。
            delta_rx = right_x * self.rotation_step_size * direction if lb_pressed and abs(right_x) > 0.0 else 0.0

            return delta_x, delta_y, delta_z, delta_rx, delta_ry, delta_rz

        except pygame.error:
            logging.error("读取手柄失败。请确认手柄仍然连接。")
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


class GamepadControllerHID(InputController):
    """Generate motion deltas from gamepad input using HIDAPI."""

    def __init__(
        self,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        rotation_step_size=0.01,
        invert_xy_and_rotation=False,
        deadzone=0.1,
        enable_button=5,
        pause_button=4,
        home_button=3,
        enable_home_command=True,
        end_episode_button=0,
        rerecord_episode_button=2,
        stop_recording_button=1,
        right_stick_x_axis=3,
        right_stick_y_axis=4,
        left_trigger_axis=2,
        right_trigger_axis=5,
        trigger_threshold=0.5,
    ):
        """
        Initialize the HID gamepad controller.

        Args:
            step_size: Base movement step size in meters
            z_scale: Scaling factor for Z-axis movement
            deadzone: Joystick deadzone to prevent drift
        """
        require_package("hidapi", extra="gamepad", import_name="hid")
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.rotation_step_size = rotation_step_size
        self.invert_xy_and_rotation = invert_xy_and_rotation
        self.deadzone = deadzone
        self.enable_button = enable_button
        self.pause_button = pause_button
        self.home_button = home_button
        self.enable_home_command = enable_home_command
        self.end_episode_button = end_episode_button
        self.rerecord_episode_button = rerecord_episode_button
        self.stop_recording_button = stop_recording_button
        self.right_stick_x_axis = right_stick_x_axis
        self.right_stick_y_axis = right_stick_y_axis
        self.left_trigger_axis = left_trigger_axis
        self.right_trigger_axis = right_trigger_axis
        self.trigger_threshold = trigger_threshold
        self.device = None
        self.device_info = None

        # Movement values (normalized from -1.0 to 1.0)
        self.left_x = 0.0
        self.left_y = 0.0
        self.right_x = 0.0
        self.right_y = 0.0

        # Button states
        self.buttons = {}

    def find_device(self):
        """Look for the gamepad device by vendor and product ID."""
        devices = hid.enumerate()
        for device in devices:
            device_name = device["product_string"]
            if any(controller in device_name for controller in ["Logitech", "Xbox", "PS4", "PS5"]):
                return device

        logging.error(
            "No gamepad found, check the connection and the product string in HID to add your gamepad"
        )
        return None

    def start(self):
        """Connect to the gamepad using HIDAPI."""
        self.device_info = self.find_device()
        if not self.device_info:
            self.running = False
            return

        try:
            logging.info(f"Connecting to gamepad at path: {self.device_info['path']}")
            self.device = hid.device()
            self.device.open_path(self.device_info["path"])
            self.device.set_nonblocking(1)

            manufacturer = self.device.get_manufacturer_string()
            product = self.device.get_product_string()
            logging.info(f"Connected to {manufacturer} {product}")

            logging.info("Gamepad controls (HID mode):")
            logging.info("  Left analog stick: Move in X-Y plane")
            logging.info("  Right analog stick: Move in Z axis (vertical)")

        except OSError as e:
            logging.error(f"Error opening gamepad: {e}")
            logging.error("You might need to run this with sudo/admin privileges on some systems")
            self.running = False

    def stop(self):
        """Close the HID device connection."""
        if self.device:
            self.device.close()
            self.device = None

    def update(self):
        """
        Read and process the latest gamepad data.
        Due to an issue with the HIDAPI, we need to read the read the device several times in order to get a stable reading
        """
        for _ in range(10):
            self._update()

    def _update(self):
        """Read and process the latest gamepad data."""
        if not self.device or not self.running:
            return

        try:
            # Read data from the gamepad
            data = self.device.read(64)
            # Interpret gamepad data - this will vary by controller model
            # These offsets are for the Logitech RumblePad 2
            if data and len(data) >= 8:
                # Normalize joystick values from 0-255 to -1.0-1.0
                self.left_y = (data[1] - 128) / 128.0
                self.left_x = (data[2] - 128) / 128.0
                self.right_x = (data[3] - 128) / 128.0
                self.right_y = (data[4] - 128) / 128.0

                # Apply deadzone
                self.left_y = 0 if abs(self.left_y) < self.deadzone else self.left_y
                self.left_x = 0 if abs(self.left_x) < self.deadzone else self.left_x
                self.right_x = 0 if abs(self.right_x) < self.deadzone else self.right_x
                self.right_y = 0 if abs(self.right_y) < self.deadzone else self.right_y

                # Check if RB is pressed then the intervention flag should be set
                self.intervention_flag = data[6] in [2, 6, 10, 14]

                # Check if RT is pressed
                self.open_gripper_command = data[6] in [8, 10, 12]

                # Check if LT is pressed
                self.close_gripper_command = data[6] in [4, 6, 12]

        except OSError as e:
            logging.error(f"Error reading from gamepad: {e}")

    def get_deltas(self):
        """Get the current movement deltas from gamepad state."""
        # Calculate deltas - invert as needed based on controller orientation
        delta_x = -self.left_x * self.x_step_size  # Forward/backward
        delta_y = -self.left_y * self.y_step_size  # Left/right
        delta_z = -self.right_y * self.z_step_size  # Up/down

        return delta_x, delta_y, delta_z, 0.0, 0.0, 0.0
