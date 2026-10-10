from unittest.mock import MagicMock

import numpy as np

from lerobot.datasets import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.processor import make_default_processors
from lerobot.robots.ur3_robotiq import UR3Robotiq, UR3RobotiqRobotConfig
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.feature_utils import combine_feature_dicts


def test_record_loop_writes_relative_eef_action_instead_of_gamepad_euler_delta():
    robot = UR3Robotiq(
        UR3RobotiqRobotConfig(
            recording_action_mode="eef_relative",
            gripper_binary_control=False,
            cameras={},
        )
    )
    robot.rtde_control = MagicMock()
    robot.rtde_control.servoL.return_value = True
    robot.rtde_receive = MagicMock()
    robot.rtde_receive.getActualQ.return_value = [0.0] * 6
    robot.rtde_receive.getActualTCPPose.return_value = [0.4, 0.0, 0.2, 0.0, 0.0, 0.0]
    robot.rtde_receive.isProtectiveStopped.return_value = False
    robot.rtde_receive.isEmergencyStopped.return_value = False
    robot.gripper = MagicMock()
    robot.gripper.is_connected = True
    robot.gripper.get_status.return_value = {"gPO": 128, "gOBJ": 0, "gFLT": 0}
    robot.gripper.set_position.return_value = 128 / 255

    teleop = MagicMock(spec=GamepadTeleop)
    teleop.get_action.return_value = {
        "delta_x": 0.01, "delta_y": 0.0, "delta_z": 0.0,
        "delta_rx": 0.0, "delta_ry": 0.0, "delta_rz": 0.0,
        "gripper": 0.5,
    }
    teleop.get_teleop_events.side_effect = [{}, {TeleopEvents.END_EPISODE: True}]
    teleop_processor, action_processor, observation_processor = make_default_processors()

    dataset = MagicMock()
    dataset.fps = 25
    dataset.features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            teleop_processor, create_initial_features(action=robot.recording_action_features)
        ),
        aggregate_pipeline_dataset_features(
            observation_processor, create_initial_features(observation=robot.observation_features)
        ),
    )

    record_loop(
        robot=robot,
        events={"exit_early": False, "stop_recording": False},
        fps=25,
        teleop_action_processor=teleop_processor,
        robot_action_processor=action_processor,
        robot_observation_processor=observation_processor,
        dataset=dataset,
        teleop=teleop,
        control_time_s=1,
        single_task="Pick up block 0",
    )

    frame = dataset.add_frame.call_args.args[0]
    assert dataset.features["action"]["names"] == list(robot.recording_action_features)
    assert frame["observation.state"].shape == (17,)
    np.testing.assert_allclose(frame["action"], [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 128 / 255])
    assert frame["task"] == "Pick up block 0"
