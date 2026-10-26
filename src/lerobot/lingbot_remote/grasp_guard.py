"""Coordinate close intent, actual Modbus contact and fresh replanning before lift."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


class GraspDescentCompensation:
    """One feedback-controlled base-Z descent before a debounced close command."""

    def __init__(self, distance_m: float, speed_m_s: float = 0.01, timeout_s: float = 20.0):
        if not math.isfinite(distance_m) or not 0 < distance_m <= 0.05:
            raise ValueError("grasp_extra_descent_m must be in (0, 0.05]")
        if any(not math.isfinite(v) or v <= 0 for v in (speed_m_s, timeout_s)):
            raise ValueError("Descent speed and timeout must be finite and positive")
        if speed_m_s > 0.02:
            raise ValueError("grasp_descent_speed_m_s must be <= 0.02")
        self.distance_m = distance_m
        self.speed_m_s = speed_m_s
        self.timeout_s = timeout_s
        self.phase = "ready"
        self.target_position = None
        self.target_rotation = None
        self.started = None
        self.close_command_time = None
        self._settled_steps = 0

    @property
    def active(self) -> bool:
        return self.phase in {"descending", "closing"}

    @staticmethod
    def pose(observation: dict) -> tuple[np.ndarray, Rotation]:
        position = np.array([observation[f"tcp.{axis}"] for axis in "xyz"], dtype=float)
        quaternion = np.array([observation[f"tcp.q{axis}"] for axis in "xyzw"], dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise RuntimeError("Invalid TCP feedback during grasp descent")
        if np.linalg.norm(quaternion) < 1e-8:
            raise RuntimeError("Invalid TCP quaternion during grasp descent")
        return position, Rotation.from_quat(quaternion)

    def start(self, observation: dict, now: float, min_z=None, max_z=None) -> None:
        if self.phase != "ready":
            raise RuntimeError("Grasp descent has already been used; wait for actual gripper reopening")
        position, rotation = self.pose(observation)
        target = position.copy()
        target[2] -= self.distance_m
        if (min_z is not None and target[2] < min_z) or (max_z is not None and target[2] > max_z):
            raise RuntimeError("Requested grasp descent exceeds the configured TCP Z bounds")
        self.target_position = target
        self.target_rotation = rotation
        self.started = now
        self._settled_steps = 0
        self.phase = "descending"

    @staticmethod
    def require_open(status: dict | None, now: float, open_position: float, max_age_s: float) -> None:
        stamp = None if status is None else status.get("timestamp")
        if stamp is None or not math.isfinite(stamp) or not 0 <= now - stamp <= max_age_s:
            raise RuntimeError("Gripper feedback is stale before/during descent; motion stopped")
        if not (
            status.get("gFLT") == 0
            and status.get("gACT") == 1
            and status.get("gSTA") == 3
            and status.get("gGTO") == 1
            and status.get("gOBJ") == 3
            and abs(status.get("gPR", -255) / 255 - open_position) <= 1 / 255
            and abs(status.get("gPO", -255) / 255 - open_position) <= 0.03
        ):
            raise RuntimeError("Gripper is not confirmed open before/during descent; motion stopped")

    def action(
        self,
        observation: dict,
        now: float,
        period_s: float,
        max_tcp_delta: float,
        max_rotation_delta: float,
        open_position: float,
        closed_position: float,
    ) -> dict[str, float]:
        position, rotation = self.pose(observation)
        if self.phase == "closing":
            # Stay at the compensated grasp pose until the existing guard confirms closing.
            return {
                **dict.fromkeys((f"eef.delta_{axis}" for axis in "xyz"), 0.0),
                **dict.fromkeys((f"eef.delta_q{axis}" for axis in "xyz"), 0.0),
                "eef.delta_qw": 1.0,
                "gripper": closed_position,
            }
        if self.phase != "descending":
            raise RuntimeError("No active grasp descent")
        if now - self.started >= self.timeout_s:
            raise RuntimeError("Grasp descent timed out before reaching the target; gripper kept open")
        error = self.target_position - position
        if position[2] < self.target_position[2] - 0.002:
            raise RuntimeError("TCP descended below the compensation target; motion stopped")
        rotation_error = (rotation.inv() * self.target_rotation).as_rotvec()
        angle = float(np.linalg.norm(rotation_error))
        reached = np.linalg.norm(error) <= 0.001 and angle <= 0.01
        self._settled_steps = self._settled_steps + 1 if reached else 0
        step = min(self.speed_m_s * period_s, max_tcp_delta)
        norm = float(np.linalg.norm(error))
        translation = error * min(1.0, step / max(norm, 1e-12))
        if angle > max_rotation_delta:
            rotation_error *= max_rotation_delta / angle
        quaternion = Rotation.from_rotvec(rotation_error).as_quat()
        return {
            **dict(zip((f"eef.delta_{axis}" for axis in "xyz"), translation.tolist(), strict=True)),
            **dict(zip((f"eef.delta_q{axis}" for axis in "xyzw"), quaternion.tolist(), strict=True)),
            "gripper": closed_position if self._settled_steps >= 3 else open_position,
        }

    def close_accepted(self, now: float) -> None:
        if self.phase != "descending":
            raise RuntimeError("No descent awaiting a close command")
        self.phase = "closing"
        self.close_command_time = now

    def close_confirmed(self) -> None:
        if self.phase == "closing":
            self.phase = "holding"

    def observe_open(
        self, status: dict | None, target: float, open_position: float, now: float, max_age_s: float
    ):
        if self.phase != "holding" or status is None or target != open_position:
            return
        stamp = status.get("timestamp", float("-inf"))
        if not math.isfinite(stamp) or not 0 <= now - stamp <= max_age_s or stamp <= self.close_command_time:
            return
        if (
            status.get("gFLT") == 0
            and status.get("gACT") == 1
            and status.get("gSTA") == 3
            and status.get("gGTO") == 1
            and status.get("gOBJ") == 3
            and abs(status.get("gPR", -255) / 255 - open_position) <= 1 / 255
            and abs(status.get("gPO", -255) / 255 - open_position) <= 0.03
        ):
            self.phase = "ready"


class GraspExecutionGuard:
    def __init__(
        self,
        closed_position=1.0,
        close_timeout_s=2.0,
        status_max_age_s=0.6,
        require_contact=True,
        freeze_tcp_while_closing=True,
        block_lift_until_closed=True,
    ):
        if not 0 < closed_position <= 1 or any(
            not math.isfinite(value) or value <= 0 for value in (close_timeout_s, status_max_age_s)
        ):
            raise ValueError("Invalid grasp coordination parameters")
        self.closed_byte = round(closed_position * 255)
        self.closed_position = closed_position
        self.close_timeout_s = close_timeout_s
        self.status_max_age_s = status_max_age_s
        self.require_contact = require_contact
        self.freeze_tcp_while_closing = freeze_tcp_while_closing
        self.block_lift_until_closed = block_lift_until_closed
        self.phase = "approach"
        self.close_started = None

    def observe(self, status: dict | None, now: float) -> bool:
        """Return True once on fresh contact or an explicitly allowed empty close."""
        if self.phase != "closing":
            return False
        if now - self.close_started >= self.close_timeout_s:
            raise RuntimeError(
                "Grasp not confirmed before timeout; motion stopped. Check alignment before restarting."
            )
        stamp = None if status is None else status.get("timestamp")
        if stamp is None or not math.isfinite(stamp) or now - stamp > self.status_max_age_s:
            if now - self.close_started > self.status_max_age_s:
                raise RuntimeError("Gripper status is stale during closing; motion stopped.")
            return False
        # Observations read before the close write cannot confirm that command.
        if stamp <= self.close_started:
            return False
        if status["gFLT"] != 0 or status["gACT"] != 1 or status["gSTA"] != 3:
            raise RuntimeError(f"Gripper fault/not ready during closing: {status}")
        if status["gGTO"] != 1 or abs(status["gPR"] - self.closed_byte) > 1:
            return False
        if status["gOBJ"] == 2:
            self.phase = "holding"
            return True
        if status["gOBJ"] == 3:
            if not self.require_contact:
                self.phase = "holding"
                return True
            raise RuntimeError(
                "Gripper finished closing without contact; motion stopped. Check alignment before retrying."
            )
        return False

    def apply(self, action: dict, closing_pending: bool, now: float) -> dict:
        result = dict(action)
        if result["gripper"] == self.closed_position and self.phase == "approach":
            self.phase = "closing"
            self.close_started = now
        elif result["gripper"] != self.closed_position and self.phase == "holding":
            self.phase = "approach"
            self.close_started = None
        if self.phase == "closing":
            result["gripper"] = self.closed_position
            if self.freeze_tcp_while_closing:
                for axis in ("x", "y", "z"):
                    result[f"eef.delta_{axis}"] = 0.0
                for axis in ("x", "y", "z"):
                    result[f"eef.delta_q{axis}"] = 0.0
                result["eef.delta_qw"] = 1.0
            elif self.block_lift_until_closed:
                # Preserve model alignment/descent, but wait for feedback before lifting.
                result["eef.delta_z"] = min(0.0, result["eef.delta_z"])
        elif self.phase == "approach" and closing_pending and self.block_lift_until_closed:
            result["eef.delta_z"] = min(0.0, result["eef.delta_z"])
        return result
