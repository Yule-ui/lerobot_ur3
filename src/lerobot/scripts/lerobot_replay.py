# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Replays the actions of an episode from a dataset on a robot.

Requires: pip install 'lerobot[core_scripts]'  (includes dataset + hardware + viz extras)

Examples:

```shell
lerobot-replay \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.id=black \
    --dataset.repo_id=<USER>/record-test \
    --dataset.episode=0
```

Example replay with bimanual so100:
```shell
lerobot-replay \
  --robot.type=bi_so_follower \
  --robot.left_arm_port=/dev/tty.usbmodem5A460851411 \
  --robot.right_arm_port=/dev/tty.usbmodem5A460812391 \
  --robot.id=bimanual_follower \
  --dataset.repo_id=${HF_USER}/bimanual-so100-handover-cube \
  --dataset.episode=0
```

"""

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from pprint import pformat

import numpy as np

from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.video_utils import StreamingVideoEncoder
from lerobot.processor import (
    make_default_robot_action_processor,
)
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    so_follower,
    unitree_g1,
    ur3_robotiq,
)
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import (
    init_logging,
    log_say,
)


@dataclass
class DatasetReplayConfig:
    # Dataset identifier. By convention it should match '{hf_username}/{dataset_name}' (e.g. `lerobot/test`).
    repo_id: str
    # Episode to replay.
    episode: int
    # Root directory where the dataset will be stored (e.g. 'dataset/path'). If None, defaults to $HF_LEROBOT_HOME/repo_id.
    root: str | Path | None = None
    # Limit the frames per second. By default, uses the policy fps.
    fps: int = 30


@dataclass
class ReplayConfig:
    robot: RobotConfig
    dataset: DatasetReplayConfig
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Save live replay camera frames as MP4s, independently of source dataset images.
    video_output_dir: str | Path | None = None
    # UR3: verify homing before replaying any action or recording camera frames.
    start_from_home: bool = False
    home_joint_tolerance_rad: float = 0.02

    def __post_init__(self):
        if self.start_from_home:
            if not isinstance(self.robot, ur3_robotiq.UR3RobotiqRobotConfig):
                raise ValueError("Replay start_from_home currently supports UR3/Robotiq only.")
            if not math.isfinite(self.home_joint_tolerance_rad) or self.home_joint_tolerance_rad <= 0:
                raise ValueError("home_joint_tolerance_rad must be finite and positive.")
            if len(self.robot.home_pose) != 6 or not all(math.isfinite(q) for q in self.robot.home_pose):
                raise ValueError("robot.home_pose must contain six finite joint angles.")
            for name in ("max_joint_velocity", "max_joint_acceleration"):
                value = getattr(self.robot, name)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"robot.{name} must be finite and positive.")


def prepare_replay_home(robot: Robot, cfg: ReplayConfig) -> None:
    if not cfg.start_from_home:
        return
    logging.info("回放前自动回 home；到位前不回放动作、不录制视频。")
    robot.go_home()
    actual = np.asarray(robot.rtde_receive.getActualQ(), dtype=float)
    target = np.asarray(cfg.robot.home_pose, dtype=float)
    if actual.shape != (6,) or not np.isfinite(actual).all():
        raise RuntimeError("Invalid joint feedback after homing; replay cancelled.")
    error = float(np.abs(actual - target).max())
    if error > cfg.home_joint_tolerance_rad:
        raise RuntimeError(f"Home not reached (joint error {error:.6f} rad); replay cancelled.")
    logging.info("Home 已确认，最大关节误差 %.6f rad；开始回放并录制视频。", error)


@parser.wrap()
def replay(cfg: ReplayConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    robot_action_processor = make_default_robot_action_processor()

    robot = make_robot_from_config(cfg.robot)
    dataset = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, episodes=[cfg.dataset.episode])

    actions = dataset.select_columns(ACTION)

    video_encoder = None
    video_dir = None
    video_started = False
    if cfg.video_output_dir is not None:
        if not cfg.robot.cameras:
            raise ValueError("video_output_dir requires configured robot cameras.")
        for name, camera_cfg in cfg.robot.cameras.items():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Invalid video camera name: {name!r}")
            if not getattr(camera_cfg, "use_rgb", True):
                raise ValueError(f"Replay video requires RGB capture for camera {name!r}.")
        video_encoder = StreamingVideoEncoder(
            fps=dataset.fps,
            rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=23),
            encoder_threads=1,
        )
        video_dir = Path(cfg.video_output_dir)
        video_dir.mkdir(parents=True, exist_ok=False)

    try:
        robot.connect()
        prepare_replay_home(robot, cfg)
        if video_encoder is not None:
            video_encoder.start_episode(list(cfg.robot.cameras), video_dir)
            video_started = True
        log_say("Replaying episode", cfg.play_sounds, blocking=True)
        for idx in range(dataset.num_frames):
            start_episode_t = time.perf_counter()

            action_array = actions[idx][ACTION]
            action = {}
            for i, name in enumerate(dataset.features[ACTION]["names"]):
                action[name] = action_array[i]

            robot_obs = robot.get_observation()
            if video_encoder is not None:
                for name, camera_cfg in cfg.robot.cameras.items():
                    image = robot_obs[name]
                    if getattr(camera_cfg, "color_mode", "rgb") == "bgr":
                        image = image[..., ::-1]
                    video_encoder.feed_frame(name, image)

            processed_action = robot_action_processor((action, robot_obs))

            _ = robot.send_action(processed_action)

            dt_s = time.perf_counter() - start_episode_t
            precise_sleep(max(1 / dataset.fps - dt_s, 0.0))
    finally:
        # Release robot control before waiting for pending video encoding.
        try:
            robot.disconnect()
        finally:
            if video_encoder is not None:
                try:
                    if video_started:
                        for name, (source, _) in video_encoder.finish_episode().items():
                            if source.exists():
                                destination = video_dir / f"{name}.mp4"
                                source.rename(destination)
                                source.parent.rmdir()
                                logging.info("Saved live replay video: %s", destination)
                finally:
                    video_encoder.close()


def main():
    register_third_party_plugins()
    replay()


if __name__ == "__main__":
    main()
