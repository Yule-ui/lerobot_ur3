"""Coordinate close intent, actual Modbus contact and fresh replanning before lift."""

import math


class GraspExecutionGuard:
    def __init__(
        self,
        closed_position=1.0,
        close_timeout_s=2.0,
        status_max_age_s=0.6,
        require_contact=True,
        freeze_tcp_while_closing=True,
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
            else:
                # Preserve model alignment/descent, but wait for feedback before lifting.
                result["eef.delta_z"] = min(0.0, result["eef.delta_z"])
        elif self.phase == "approach" and closing_pending:
            result["eef.delta_z"] = min(0.0, result["eef.delta_z"])
        return result
