# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Base rollout strategy: autonomous policy execution with no data recording."""

from __future__ import annotations

import logging
import time

from lerobot.utils.cycle_timer import CycleTimer

from ..context import RolloutContext
from .core import RolloutStrategy, send_next_action

logger = logging.getLogger(__name__)


class BaseStrategy(RolloutStrategy):
    """Autonomous policy rollout with no data recording.

    All actions flow through the ``robot_action_processor`` pipeline
    before reaching the robot.
    """

    def setup(self, ctx: RolloutContext) -> None:
        """Initialise the inference engine."""
        self._init_engine(ctx)
        logger.info("Base strategy ready")

    @staticmethod
    def _update_gripper_completion_state(
        cfg,
        action_dict: dict | None,
        elapsed_s: float,
        close_seen: bool,
        release_since_s: float | None,
    ) -> tuple[bool, float | None, bool]:
        """Return updated gripper completion state and whether rollout should stop."""
        if not cfg.stop_on_gripper_release or action_dict is None:
            return close_seen, release_since_s, False

        if elapsed_s < cfg.stop_gripper_min_runtime_s:
            return close_seen, release_since_s, False

        if cfg.stop_gripper_action_key not in action_dict:
            return close_seen, release_since_s, False

        gripper_value = float(action_dict[cfg.stop_gripper_action_key])
        if gripper_value >= cfg.stop_gripper_close_threshold:
            if not close_seen:
                logger.info(
                    "Auto-stop gripper close detected: %s=%.3f >= %.3f",
                    cfg.stop_gripper_action_key,
                    gripper_value,
                    cfg.stop_gripper_close_threshold,
                )
            return True, None, False

        if close_seen and gripper_value <= cfg.stop_gripper_open_threshold:
            if release_since_s is None:
                logger.info(
                    "Auto-stop gripper release candidate: %s=%.3f <= %.3f",
                    cfg.stop_gripper_action_key,
                    gripper_value,
                    cfg.stop_gripper_open_threshold,
                )
                release_since_s = elapsed_s
            if elapsed_s - release_since_s >= cfg.stop_gripper_release_dwell_s:
                logger.info(
                    "Auto-stop gripper release confirmed after %.2fs dwell",
                    elapsed_s - release_since_s,
                )
                return close_seen, release_since_s, True
            return close_seen, release_since_s, False

        return close_seen, None, False

    def run(self, ctx: RolloutContext) -> None:
        """Run the autonomous control loop until shutdown or duration expires."""
        engine = self._engine
        cfg = ctx.runtime.cfg
        robot = ctx.hardware.robot_wrapper
        interpolator = self._interpolator

        timer = CycleTimer(
            cfg.fps,
            interpolator.multiplier,
            records_data=False,
            report=ctx.runtime.cadence_report,
        )

        start_time = time.perf_counter()
        gripper_close_seen = False
        gripper_release_since_s = None
        engine.resume()
        logger.info("Base strategy control loop started")

        try:
            while not ctx.runtime.shutdown_event.is_set():
                timer.tick(new_cycle=interpolator.needs_new_action())

                elapsed_s = time.perf_counter() - start_time
                if cfg.duration > 0 and elapsed_s >= cfg.duration:
                    logger.info("Duration limit reached (%.0fs)", cfg.duration)
                    break

                with timer.section("observe"):
                    obs = robot.get_observation()
                with timer.section("process_obs"):
                    obs_processed = self._process_observation_and_notify(ctx.processors, obs)

                if self._handle_warmup(cfg.use_torch_compile, timer):
                    continue

                action_dict = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                with timer.section("telemetry"):
                    self._log_telemetry(obs_processed, action_dict, ctx.runtime)

                gripper_close_seen, gripper_release_since_s, should_stop = (
                    self._update_gripper_completion_state(
                        cfg,
                        action_dict,
                        elapsed_s,
                        gripper_close_seen,
                        gripper_release_since_s,
                    )
                )
                if should_stop:
                    break

                # Service the text-query channel (/vqa answers, /autosteer turns) at
                # the end of the tick; no-op when nothing is queued.
                with timer.section("query"):
                    engine.pump_query(obs_processed)

                timer.wait()
        finally:
            logger.info("Base strategy control loop ended")
            timer.log_run_summary()

    def teardown(self, ctx: RolloutContext) -> None:
        """Disconnect hardware and stop inference."""
        self._teardown_hardware(
            ctx.hardware,
            return_to_initial_position=ctx.runtime.cfg.return_to_initial_position,
        )
        logger.info("Base strategy teardown complete")
