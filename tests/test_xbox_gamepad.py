#!/usr/bin/env python

"""Ubuntu 下 Xbox Controller 独立检测脚本。

运行方式：

```bash
python tests/test_xbox_gamepad.py
```

这个脚本只依赖 pygame，不依赖 ROS2，也不依赖 LeRobot teleop。
它会打印所有 joystick 设备、axis、button 的实时状态，方便确认 Xbox 手柄在当前系统下的真实映射。
"""

import time

import pygame


def _safe_call(func, default="不支持"):
    """某些 pygame 版本/后端不支持 guid、power level 等信息，这里统一兜底。"""
    try:
        return func()
    except Exception:
        return default


def _print_device_info(joystick: pygame.joystick.Joystick) -> None:
    """打印单个 joystick 的基础信息。"""
    print("\n================ Joystick 设备信息 ================")
    print(f"ID: {joystick.get_id()}")
    print(f"名称: {joystick.get_name()}")
    print(f"GUID/厂商信息: {_safe_call(joystick.get_guid)}")
    print(f"电量信息: {_safe_call(joystick.get_power_level)}")
    print(f"axis 数量: {joystick.get_numaxes()}")
    print(f"button 数量: {joystick.get_numbuttons()}")
    print(f"hat 数量: {joystick.get_numhats()}")
    print("====================================================")


def _print_mapping_hint(joystick: pygame.joystick.Joystick) -> None:
    """打印常见 Xbox 映射提示，但不假设它一定正确。"""
    num_axes = joystick.get_numaxes()
    print("\n常见 Xbox axis 映射参考，实际以实时输出为准：")
    if num_axes > 0:
        print("  左摇杆 X: 通常是 axis 0")
    if num_axes > 1:
        print("  左摇杆 Y: 通常是 axis 1")
    if num_axes > 2:
        print("  右摇杆 X / LT: 可能是 axis 2，取决于驱动")
    if num_axes > 3:
        print("  右摇杆 Y: 通常是 axis 3")
    if num_axes > 4:
        print("  LT / RT / 右摇杆: 可能占用 axis 4/5")
    print("\n请操作每个摇杆、LT、RT、RB 等按钮，观察下面哪个编号发生变化。")
    print("后续可据此映射：左摇杆 -> UR3e xyz，右摇杆 -> 姿态控制，LT/RT -> Robotiq 夹爪。\n")


def _format_axes(joystick: pygame.joystick.Joystick) -> str:
    """读取并格式化所有 axis 当前值。"""
    values = []
    for axis_id in range(joystick.get_numaxes()):
        value = joystick.get_axis(axis_id)
        values.append(f"axis {axis_id}: {value:+.4f}")
    return " | ".join(values)


def _format_buttons(joystick: pygame.joystick.Joystick) -> str:
    """读取并格式化所有 button 当前状态。"""
    values = []
    for button_id in range(joystick.get_numbuttons()):
        pressed = joystick.get_button(button_id)
        values.append(f"button {button_id}: {pressed}")
    return " | ".join(values)


def _format_hats(joystick: pygame.joystick.Joystick) -> str:
    """读取并格式化方向键/十字键 hat 当前状态。"""
    values = []
    for hat_id in range(joystick.get_numhats()):
        values.append(f"hat {hat_id}: {joystick.get_hat(hat_id)}")
    return " | ".join(values)


def main() -> None:
    pygame.init()
    pygame.joystick.init()

    try:
        joystick_count = pygame.joystick.get_count()
        print(f"检测到 joystick 数量: {joystick_count}")

        if joystick_count == 0:
            print("没有检测到手柄。请确认 Xbox Controller 已连接，并检查 Ubuntu 是否识别该设备。")
            return

        joysticks = []
        for joystick_id in range(joystick_count):
            joystick = pygame.joystick.Joystick(joystick_id)
            joystick.init()
            joysticks.append(joystick)
            _print_device_info(joystick)
            _print_mapping_hint(joystick)

        print("开始实时读取输入。按 Ctrl+C 退出。\n")

        while True:
            # 必须持续 pump/event.get，否则 pygame 的手柄状态不会稳定刷新。
            for event in pygame.event.get():
                if event.type == pygame.JOYDEVICEADDED:
                    print(f"\n检测到新 joystick 连接: device_index={event.device_index}")
                elif event.type == pygame.JOYDEVICEREMOVED:
                    print(f"\n检测到 joystick 断开: instance_id={event.instance_id}")

            print("\033[H\033[J", end="")
            print("Xbox Controller 实时输入检测，按 Ctrl+C 退出\n")

            for joystick in joysticks:
                print(f"[Joystick {joystick.get_id()}] {joystick.get_name()}")
                print("Axes:")
                print("  " + _format_axes(joystick))
                print("Buttons:")
                print("  " + _format_buttons(joystick))
                hats = _format_hats(joystick)
                if hats:
                    print("Hats:")
                    print("  " + hats)
                print()

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，退出 Xbox 手柄测试。")
    finally:
        for joystick_id in range(pygame.joystick.get_count()):
            try:
                pygame.joystick.Joystick(joystick_id).quit()
            except Exception:
                pass
        pygame.joystick.quit()
        pygame.quit()
        print("pygame 资源已释放。")


if __name__ == "__main__":
    main()
