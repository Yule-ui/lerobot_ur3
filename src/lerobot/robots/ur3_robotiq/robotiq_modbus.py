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

"""Robotiq 2F-140 control over USB-RS485 Modbus RTU."""

import logging
import os
import time
from contextlib import suppress

from lerobot.utils.import_utils import require_package

logger = logging.getLogger(__name__)

DEFAULT_PORT = "/dev/robotiq_gripper"
DEFAULT_BAUDRATE = 115200
DEFAULT_SLAVE_ID = 9

COMMAND_REGISTER = 0x03E8
STATUS_REGISTER = 0x07D0
NUM_REGISTERS = 3


class RobotiqModbusError(RuntimeError):
    """Raised when the Robotiq gripper Modbus connection or register access fails."""


class RobotiqModbusGripper:
    """Robotiq 2F gripper controlled directly through a USB-RS485 adapter."""

    def __init__(
        self,
        port: str = DEFAULT_PORT,
        baudrate: int = DEFAULT_BAUDRATE,
        slave_id: int = DEFAULT_SLAVE_ID,
        speed: int = 100,
        force: int = 100,
        timeout_s: float = 1.0,
        activate_on_connect: bool = True,
    ):
        self.port = port
        self.baudrate = int(baudrate)
        self.slave_id = int(slave_id)
        self.speed = int(speed)
        self.force = int(force)
        self.timeout_s = float(timeout_s)
        self.activate_on_connect = activate_on_connect
        self.instrument = None

    @property
    def is_connected(self) -> bool:
        return self.instrument is not None

    def connect(self) -> None:
        if not os.path.exists(self.port):
            raise FileNotFoundError("Robotiq USB-RS485 device not found")

        require_package("minimalmodbus", extra="ur3_robotiq")
        import minimalmodbus

        self.instrument = minimalmodbus.Instrument(self.port, self.slave_id)
        self.instrument.serial.baudrate = self.baudrate
        self.instrument.serial.bytesize = 8
        self.instrument.serial.parity = "N"
        self.instrument.serial.stopbits = 1
        self.instrument.serial.timeout = self.timeout_s
        self.instrument.mode = minimalmodbus.MODE_RTU
        self.instrument.clear_buffers_before_each_transaction = True
        self.instrument.close_port_after_each_call = False

        if self.activate_on_connect:
            self.activate()

    def disconnect(self) -> None:
        if self.instrument is not None:
            with suppress(Exception):
                self.instrument.serial.close()
            self.instrument = None

    def _require_connected(self):
        if self.instrument is None:
            raise RobotiqModbusError("Robotiq gripper is not connected.")
        return self.instrument

    @staticmethod
    def _clip_byte(value: int | float) -> int:
        return max(0, min(255, int(round(float(value)))))

    @staticmethod
    def _position_to_byte(position: int | float) -> int:
        value = float(position)
        if 0.0 <= value <= 1.0:
            return round(value * 255)
        return RobotiqModbusGripper._clip_byte(value)

    def _write_registers(self, registers: list[int]) -> None:
        instrument = self._require_connected()
        try:
            instrument.write_registers(COMMAND_REGISTER, registers)
        except Exception as exc:
            raise RobotiqModbusError(
                f"Modbus register error while writing {registers} at 0x{COMMAND_REGISTER:04X}: {exc}"
            ) from exc

    def _read_status_registers(self) -> list[int]:
        instrument = self._require_connected()
        try:
            return instrument.read_registers(STATUS_REGISTER, NUM_REGISTERS)
        except Exception as exc:
            raise RobotiqModbusError(
                f"Modbus register error while reading {NUM_REGISTERS} registers at 0x{STATUS_REGISTER:04X}: {exc}"
            ) from exc

    @staticmethod
    def _registers_to_bytes(registers: list[int]) -> list[int]:
        data = []
        for register in registers:
            data.extend([(register >> 8) & 0xFF, register & 0xFF])
        return data

    def get_status(self) -> dict[str, int | list[int]]:
        registers = self._read_status_registers()
        data = self._registers_to_bytes(registers)
        return {
            "registers": registers,
            "bytes": data,
            "gACT": data[0] & 0x01,
            "gGTO": (data[0] >> 3) & 0x01,
            "gSTA": (data[0] >> 4) & 0x03,
            "gOBJ": (data[0] >> 6) & 0x03,
            "gFLT": data[2],
            "gPR": data[3],
            "gPO": data[4],
            "gCU": data[5],
        }

    def _wait_for_activation(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_status = None
        while time.monotonic() < deadline:
            last_status = self.get_status()
            if last_status["gACT"] == 1 and last_status["gSTA"] == 3:
                return
            time.sleep(0.1)
        raise RobotiqModbusError(f"Timed out waiting for Robotiq activation. Last status: {last_status}")

    def activate(self) -> None:
        # Reset then activate. 0x0100 sets rACT. Motion commands set rGTO later.
        self._write_registers([0x0000, 0x0000, 0x0000])
        time.sleep(0.1)
        self._write_registers([0x0100, 0x0000, 0x0000])
        self._wait_for_activation()

    def move(self, position: int | float, speed: int | None = None, force: int | None = None) -> int:
        position_byte = self._position_to_byte(position)
        speed_byte = self._clip_byte(self.speed if speed is None else speed)
        force_byte = self._clip_byte(self.force if force is None else force)
        # Robotiq output bytes: action, reserved, reserved, position, speed, force.
        # Both speed and force belong to register 0x03EA (high/low byte).
        self._write_registers([0x0900, position_byte, (speed_byte << 8) | force_byte])
        return position_byte

    def open(self) -> int:
        return self.move(0)

    def close(self) -> int:
        return self.move(255)

    def set_position(self, position: float) -> float:
        return self.move(position) / 255.0

    def get_position(self) -> float:
        status = self.get_status()
        return int(status["gPO"]) / 255.0

    def get_object_detection(self) -> int:
        status = self.get_status()
        return int(status["gOBJ"])

    def get_fault(self) -> int:
        status = self.get_status()
        return int(status["gFLT"])
