#!/usr/bin/env python

"""读取 Robotiq 2F-140 USB-RS485 Modbus 状态参数。

运行示例：

    python src/test/read_robotiq_gripper_params.py

    python src/test/read_robotiq_gripper_params.py \
        --port /dev/robotiq_gripper \
        --baudrate 115200 \
        --slave-id 9 \
        --loop \
        --interval-s 0.5

    python src/test/read_robotiq_gripper_params.py \
        --close \
        --speed 80 \
        --force 255 \
        --samples 20 \
        --interval-s 0.2

默认只读取状态寄存器，不会发送激活、开合或移动命令。
"""

from __future__ import annotations

import argparse
import time
from contextlib import suppress

from lerobot.robots.ur3_robotiq.robotiq_modbus import (
    DEFAULT_BAUDRATE,
    DEFAULT_PORT,
    DEFAULT_SLAVE_ID,
    RobotiqModbusError,
    RobotiqModbusGripper,
)


GSTA_MEANING = {
    0: "复位/未激活",
    1: "激活中",
    2: "未使用/保留状态",
    3: "已激活",
}

GOBJ_MEANING = {
    0: "手指正在运动，未检测到物体",
    1: "打开方向检测到物体",
    2: "闭合方向检测到物体",
    3: "已到达目标位置，未检测到物体",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="读取 Robotiq 2F-140 夹爪状态参数")
    parser.add_argument("--port", default=DEFAULT_PORT, help="USB-RS485 串口设备名")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help="Modbus RTU 波特率")
    parser.add_argument("--slave-id", type=int, default=DEFAULT_SLAVE_ID, help="Modbus 从站 ID")
    parser.add_argument("--timeout-s", type=float, default=1.0, help="串口读取超时时间，单位秒")
    parser.add_argument("--loop", action="store_true", help="循环读取夹爪状态")
    parser.add_argument("--interval-s", type=float, default=0.5, help="循环读取间隔，单位秒")
    parser.add_argument("--samples", type=int, default=1, help="动作后读取状态的次数；配合 --close/--open/--position 使用")
    parser.add_argument("--speed", type=int, default=100, help="本次动作的夹爪速度，范围 0~255")
    parser.add_argument("--force", type=int, default=100, help="本次动作的夹持力，范围 0~255")
    parser.add_argument(
        "--activate",
        action="store_true",
        help="连接后先激活夹爪。注意：该选项会向夹爪写寄存器。",
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument("--close", action="store_true", help="发送闭合命令，position=255")
    action_group.add_argument("--open", action="store_true", help="发送打开命令，position=0")
    action_group.add_argument("--position", type=int, help="发送指定目标位置，范围 0~255")
    return parser


def clip_byte(value: int) -> int:
    return max(0, min(255, int(value)))


def print_status(status: dict[str, int | list[int]]) -> None:
    """把 Robotiq 状态寄存器解码成人容易看的中文信息。"""
    gsta = int(status["gSTA"])
    gobj = int(status["gOBJ"])
    gpr = int(status["gPR"])
    gpo = int(status["gPO"])
    gcu = int(status["gCU"])
    gflt = int(status["gFLT"])

    print("-" * 72)
    print(f"原始寄存器 registers: {status['registers']}")
    print(f"原始字节 bytes:       {status['bytes']}")
    print(f"gACT 激活位:          {status['gACT']}  (1=已激活请求/激活状态)")
    print(f"gGTO 运动请求位:      {status['gGTO']}  (1=执行目标位置运动)")
    print(f"gSTA 激活状态:        {gsta}  ({GSTA_MEANING.get(gsta, '未知状态')})")
    print(f"gOBJ 物体检测:        {gobj}  ({GOBJ_MEANING.get(gobj, '未知状态')})")
    print(f"gFLT 故障码:          {gflt}  (0=无故障)")
    print(f"gPR 目标位置:         {gpr}/255")
    print(f"gPO 实际位置:         {gpo}/255  ({gpo / 255.0:.3f})")
    print(f"gCU 电流/负载读数:    {gcu}/255")


def main() -> None:
    args = build_parser().parse_args()
    speed = clip_byte(args.speed)
    force = clip_byte(args.force)

    gripper = RobotiqModbusGripper(
        port=args.port,
        baudrate=args.baudrate,
        slave_id=args.slave_id,
        speed=speed,
        force=force,
        timeout_s=args.timeout_s,
        activate_on_connect=args.activate,
    )

    try:
        print(f"连接 Robotiq 夹爪: port={args.port}, baudrate={args.baudrate}, slave_id={args.slave_id}")
        gripper.connect()

        target_position = None
        if args.close:
            target_position = 255
        elif args.open:
            target_position = 0
        elif args.position is not None:
            target_position = clip_byte(args.position)

        if target_position is not None:
            print(f"发送夹爪动作: position={target_position}, speed={speed}, force={force}")
            sent_position = gripper.move(target_position, speed=speed, force=force)
            print(f"已发送目标位置: {sent_position}/255")

        read_count = max(1, args.samples) if target_position is not None else 1
        read_index = 0
        while True:
            try:
                if args.loop or read_count > 1:
                    print(f"读取状态 #{read_index + 1}")
                print_status(gripper.get_status())
            except RobotiqModbusError as exc:
                print(f"读取夹爪状态失败: {exc}")

            read_index += 1
            if not args.loop and read_index >= read_count:
                break
            time.sleep(args.interval_s)

    except FileNotFoundError:
        print("Robotiq USB-RS485 device not found")
    except KeyboardInterrupt:
        print("\n用户中断，退出读取。")
    finally:
        with suppress(Exception):
            gripper.disconnect()


if __name__ == "__main__":
    main()
