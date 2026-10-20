"""Raw recording observations and denormalized per-step relative EEF actions."""

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.robots.ur3_robotiq.ur3_robotiq import EEF_RELATIVE_KEYS, TCP_KEYS, TCP_QUAT_KEYS, UR3_JOINT_NAMES

STATE_KEYS = [*[f"{joint}.pos" for joint in UR3_JOINT_NAMES], *TCP_KEYS, *TCP_QUAT_KEYS, "gripper.pos"]
TASKS = {str(block): f"Pick up block {block} and place it in the square area." for block in (0, 2, 6)}


def observation_to_request(observation: dict, task: str) -> dict:
    state = np.asarray([observation[key] for key in STATE_KEYS], dtype=np.float32)
    if state.shape != (17,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 17D state from the recording driver.")
    norm = np.linalg.norm(state[12:16].astype(np.float64))
    if norm < 1e-8:
        raise ValueError("Observation contains a zero TCP quaternion.")
    state[12:16] /= norm
    request = {"observation.state": state, "task": task}
    for camera in ("camera_global", "camera_wrist"):
        image = observation[camera]
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError(f"{camera} must be an RGB uint8 NumPy array.")
        if image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
            raise ValueError(f"{camera} must have shape H x W x 3.")
        # Snapshot owns the frames; a camera thread may reuse its original buffer.
        request[f"observation.images.{camera}"] = image.copy()
    return request


def validate_actions(response: dict, chunk_length: int = 50) -> np.ndarray:
    actions = np.asarray(response["action"], dtype=np.float32)
    if actions.shape != (chunk_length, 8):
        raise ValueError(f"Expected action shape ({chunk_length}, 8), got {actions.shape}.")
    if not np.isfinite(actions).all():
        raise ValueError("Action chunk contains NaN or infinity.")
    norms = np.linalg.norm(actions[:, 3:7].astype(np.float64), axis=1)
    if (norms < 1e-8).any():
        raise ValueError("Action chunk contains a zero quaternion.")
    actions = actions.copy()
    actions[:, 3:7] /= norms[:, None]
    return actions


def action_to_driver(
    action: np.ndarray,
    max_tcp_delta: float,
    max_rotation_delta: float,
    gripper_min: float = 0.5,
    gripper_max: float = 1.0,
) -> dict[str, float]:
    """Limit one action; the driver performs the only current-pose composition."""
    values = np.asarray(action, dtype=float).copy()
    if values.shape != (8,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite 8D relative EEF action.")
    if np.linalg.norm(values[3:7]) < 1e-8:
        raise ValueError("Cannot execute a zero quaternion.")
    values[:3] = np.clip(values[:3], -max_tcp_delta, max_tcp_delta)
    rotvec = Rotation.from_quat(values[3:7]).as_rotvec()
    angle = np.linalg.norm(rotvec)
    if angle > max_rotation_delta:
        rotvec *= max_rotation_delta / angle
    values[3:7] = Rotation.from_rotvec(rotvec).as_quat()
    values[7] = np.clip(values[7], gripper_min, gripper_max)
    return dict(zip([*EEF_RELATIVE_KEYS, "gripper"], map(float, values), strict=True))
