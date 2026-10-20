"""Reject close requests above demonstrated grasp heights; never invent descent motion."""

import json
import math
from pathlib import Path


def load_height_profile(path: str) -> dict:
    profile = json.loads(Path(path).read_text())
    if profile.get("version") != 1 or profile.get("reference_frame") != "base" or profile.get("units") != "m":
        raise ValueError("Unsupported grasp height profile")
    xyz = profile["home_tcp_xyz_m"]
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        raise ValueError("Invalid profile home TCP reference")
    for block in (0, 2, 6):
        task = f"Pick up block {block} and place it in the square area."
        if not math.isfinite(profile["tasks"][task]["close_max_tcp_z_m"]):
            raise ValueError("Invalid close height")
    return profile


class CloseHeightGate:
    def __init__(self, profile: dict, close_threshold=0.8, open_position=0.5, timeout_s=5.0):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Height gate timeout must be positive")
        self.profile = profile
        self.close_threshold = close_threshold
        self.open_position = open_position
        self.timeout_s = timeout_s
        self.started = None
        self.task = None

    def reset(self):
        self.started = None
        self.task = None

    def limit(self, task: str) -> float:
        return self.profile["tasks"][task]["close_max_tcp_z_m"]

    def filter(self, value: float, tcp_z: float, task: str, now: float) -> tuple[float, bool, bool]:
        if not all(math.isfinite(v) for v in (value, tcp_z, now)):
            raise ValueError("Invalid close gate input")
        if task != self.task:
            self.reset()
            self.task = task
        if tcp_z <= self.limit(task):
            self.started = None
            return value, False, False
        new_block = self.started is None and value >= self.close_threshold
        if new_block:
            self.started = now
        if self.started is None:
            return value, False, False
        if now - self.started >= self.timeout_s:
            raise RuntimeError(
                f"Close request remains above demonstrated height: z={tcp_z:.4f}m, "
                f"allowed<={self.limit(task):.4f}m; motion stopped for inspection."
            )
        return self.open_position, True, new_block
