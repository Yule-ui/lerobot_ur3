"""Optional execution filter; model outputs and recorded observation units stay unchanged."""

import math


class GripperExecutionFilter:
    def __init__(
        self,
        mode: str = "continuous",
        open_position: float = 0.5,
        closed_position: float = 1.0,
        open_threshold: float = 0.6,
        close_threshold: float = 0.8,
        confirm_steps: int = 3,
        open_confirm_steps: int | None = None,
        close_confirm_steps: int | None = None,
    ):
        if mode not in {"continuous", "hysteresis"}:
            raise ValueError("gripper_execution_mode must be continuous or hysteresis.")
        if not 0 <= open_position <= closed_position <= 1:
            raise ValueError("Invalid gripper output positions.")
        if not 0 <= open_threshold < close_threshold <= 1 or confirm_steps < 1:
            raise ValueError("Use ordered finite gripper thresholds and positive confirmation steps.")
        if mode == "hysteresis" and not open_position <= open_threshold < close_threshold <= closed_position:
            raise ValueError("Gripper thresholds must be within the execution position range.")
        self.mode = mode
        self.open_position = open_position
        self.closed_position = closed_position
        self.open_threshold = open_threshold
        self.close_threshold = close_threshold
        self.confirm_steps = confirm_steps
        self.open_confirm_steps = confirm_steps if open_confirm_steps is None else open_confirm_steps
        self.close_confirm_steps = confirm_steps if close_confirm_steps is None else close_confirm_steps
        if any(type(n) is not int or n < 1 for n in (self.open_confirm_steps, self.close_confirm_steps)):
            raise ValueError("Gripper confirmation counts must be positive integers.")
        self.target = open_position
        self._pending = None
        self._count = 0

    def reset_pending(self) -> None:
        """Drop an unconfirmed transition while retaining the current gripping target."""
        self._pending = None
        self._count = 0

    @property
    def closing_pending(self) -> bool:
        return self._pending == self.closed_position and self.target != self.closed_position

    def update(self, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Invalid gripper prediction.")
        value = max(self.open_position, min(self.closed_position, value))
        if self.mode == "continuous":
            return value
        if value >= self.close_threshold:
            requested = self.closed_position
        elif value <= self.open_threshold:
            requested = self.open_position
        else:
            self.reset_pending()
            return self.target
        if requested == self.target:
            self.reset_pending()
        else:
            if self._pending != requested:
                self._pending, self._count = requested, 0
            self._count += 1
            required = (
                self.close_confirm_steps if requested == self.closed_position else self.open_confirm_steps
            )
            if self._count >= required:
                self.target = requested
                self.reset_pending()
        return self.target
