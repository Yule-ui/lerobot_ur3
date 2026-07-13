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

"""Test a Robotiq 2F gripper over USB-RS485 Modbus RTU.

Example:

```shell
python src/lerobot/scripts/test_robotiq_modbus.py --port /dev/robotiq_gripper
```
"""

import argparse
import logging
import time

from lerobot.robots.ur3_robotiq.robotiq_modbus import (
    DEFAULT_BAUDRATE,
    DEFAULT_PORT,
    DEFAULT_SLAVE_ID,
    RobotiqModbusError,
    RobotiqModbusGripper,
)
from lerobot.utils.utils import init_logging


def _print_status(gripper: RobotiqModbusGripper, prefix: str = "status") -> None:
    status = gripper.get_status()
    print(
        f"  {prefix}: registers={status['registers']} bytes={status['bytes']} "
        f"gACT={status['gACT']} gGTO={status['gGTO']} gSTA={status['gSTA']} "
        f"gOBJ={status['gOBJ']} gFLT={status['gFLT']} gPR={status['gPR']} "
        f"gPO={status['gPO']} gCU={status['gCU']}"
    )


def _move_and_print(gripper: RobotiqModbusGripper, label: str, position: int, delay_s: float) -> None:
    print(label)
    sent = gripper.move(position)
    _print_status(gripper, "after command")
    time.sleep(delay_s)
    measured = gripper.get_position()
    print(f"  sent={sent} measured={measured:.3f}")
    _print_status(gripper, "after delay")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument("--slave-id", type=int, default=DEFAULT_SLAVE_ID)
    parser.add_argument("--speed", type=int, default=100)
    parser.add_argument("--force", type=int, default=100)
    parser.add_argument("--delay-s", type=float, default=1.0)
    args = parser.parse_args()

    init_logging()
    gripper = RobotiqModbusGripper(
        port=args.port,
        baudrate=args.baudrate,
        slave_id=args.slave_id,
        speed=args.speed,
        force=args.force,
        activate_on_connect=False,
    )

    try:
        print(f"Connecting Robotiq gripper on {args.port}...")
        gripper.connect()
        _print_status(gripper, "after connect")
        print("Activating...")
        gripper.activate()
        _print_status(gripper, "after activate")
        time.sleep(args.delay_s)
        _move_and_print(gripper, "Opening...", 0, args.delay_s)
        _move_and_print(gripper, "Closing...", 255, args.delay_s)
        _move_and_print(gripper, "Opening...", 0, args.delay_s)
    except FileNotFoundError as exc:
        logging.error(str(exc))
        raise SystemExit(1) from exc
    except RobotiqModbusError as exc:
        logging.error(str(exc))
        raise SystemExit(1) from exc
    finally:
        gripper.disconnect()


if __name__ == "__main__":
    main()
