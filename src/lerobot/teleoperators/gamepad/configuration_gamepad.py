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

from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("gamepad")
@dataclass
class GamepadTeleopConfig(TeleoperatorConfig):
    """Xbox/Linux gamepad 遥操作配置。"""

    # 是否输出夹爪控制量；True 时 action 中包含 gripper，False 时只输出 UR3 TCP 控制量。
    use_gripper: bool = True
    # 摇杆死区，范围通常为 0.0~1.0；绝对值小于该阈值的摇杆输入会被当作 0，避免漂移。
    deadzone: float = 0.05
    # 单次控制循环的 TCP 平移基础增量，单位 m；最终输出会再乘以 speed_scale。
    position_delta: float = 0.002
    # 单次控制循环的 TCP 旋转基础增量，单位 rad；最终输出会再乘以 speed_scale。
    rotation_delta: float = 0.01
    # 手柄控制速度缩放系数；实际平移/旋转输出 = delta * speed_scale。
    speed_scale: float = 3.0
    # Reverse left-stick X/Y and the RB/LB-modified rotation directions. This
    # is useful when a robot's WORLD/TCP convention differs from the default.
    invert_xy_and_rotation: bool = False
    # 夹爪打开目标位置，范围 0.0~1.0；0.0 会转换成 Robotiq position=0。
    gripper_open: float = 0.0
    # 夹爪闭合目标位置，范围 0.0~1.0；1.0 会转换成 Robotiq position=255。
    gripper_closed: float = 1.0
    # Optional command emitted before either trigger is pressed. Use 1.0 for
    # event-based grippers such as Flexiv (close=0, hold=1, open=2), so
    # connecting a gamepad does not issue an immediate open command.
    gripper_neutral: float | None = None
    # RB 按键编号；当前用作“左摇杆 X -> TCP Rz 旋转”的修饰键。
    enable_button: int = 5
    # LB 按键编号；当前用作“右摇杆 -> TCP Rx/Ry 旋转”的修饰键。
    pause_button: int = 4
    # Y 按键编号；当前映射为回到 UR3 配置中的 home_pose。
    home_button: int = 3
    # Disable this when the controlled robot does not implement go_home().
    enable_home_command: bool = True
    # A 按键编号；录制时用于提前结束当前 episode，保存并进入下一条。
    end_episode_button: int = 0
    # X 按键编号；录制时用于放弃当前 episode，并重新录这一条。
    rerecord_episode_button: int = 2
    # B 按键编号；录制时用于停止整个录制任务。
    stop_recording_button: int = 1
    # 右摇杆 X 轴编号；当前映射为 LB + 右摇杆左右 -> TCP Rx。
    right_stick_x_axis: int = 3
    # 右摇杆 Y 轴编号；当前映射为右摇杆上下 -> TCP Z，LB + 右摇杆上下 -> TCP Ry。
    right_stick_y_axis: int = 4
    # LT 扳机轴编号；当前映射为打开夹爪。
    left_trigger_axis: int = 2
    # RT 扳机轴编号；当前映射为闭合夹爪。
    right_trigger_axis: int = 5
    # LT/RT 触发阈值；扳机归一化后大于该值才认为按下。
    trigger_threshold: float = 0.5
