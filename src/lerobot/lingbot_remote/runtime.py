"""The worker owns networking; the control loop exclusively owns robot I/O."""

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .action_buffer import ActionBuffer, RequestContext
from .adapter import STATE_KEYS, action_to_driver, observation_to_request, validate_actions
from .grasp_guard import GraspDescentCompensation, GraspExecutionGuard
from .grasp_height import CloseHeightGate, load_height_profile
from .gripper import GripperExecutionFilter
from .snapshots import ObservationSnapshots

logger = logging.getLogger(__name__)


class JsonlLog:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def emit(self, event: str, **fields) -> None:
        row = {"event": event, "monotonic_s": time.monotonic(), **fields}
        with self._lock:
            self._file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            self._file.flush()

    def close(self) -> None:
        self._file.close()


@dataclass(frozen=True)
class Snapshot:
    request: dict
    generation: int
    observation_time: float
    executed_steps: int
    control_step: int


class InferenceWorker:
    def __init__(
        self,
        buffer: ActionBuffer,
        client_factory: Callable,
        task: str,
        *,
        robo_name: str = "ur3_robotiq_eef_relative",
        chunk_length: int = 50,
        max_observation_age_s: float = 2.0,
        reconnect_delay_s: float = 1.0,
        max_reconnect_delay_s: float = 10.0,
        expected_model_path: str | None = None,
        emit: Callable = lambda *args, **kwargs: None,
    ):
        self.buffer = buffer
        self.client_factory = client_factory
        self.task = task
        self.robo_name = robo_name
        self.chunk_length = chunk_length
        self.max_observation_age_s = max_observation_age_s
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_delay_s = max_reconnect_delay_s
        self.expected_model_path = expected_model_path
        self.emit = emit
        self.stop_event = threading.Event()
        self._condition = threading.Condition()
        self._snapshot = None
        self._thread = threading.Thread(target=self._run, name="lingbot-inference", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def change_task(self, task: str) -> None:
        if not task.strip():
            raise ValueError("Task must not be empty.")
        self.buffer.reset()
        with self._condition:
            self.task = task
            self._snapshot = None
            self._condition.notify_all()
        self.emit("task_reset", task=task, **self.buffer.status())
        logger.info("已清空动作队列，等待服务端 reset 后使用任务：%s", task)

    def publish(self, observation: dict, observation_time: float, control_step: int) -> None:
        generation, executed_steps = self.buffer.position()
        request = observation_to_request(observation, self.task)
        with self._condition:
            self._snapshot = Snapshot(request, generation, observation_time, executed_steps, control_step)
            self._condition.notify_all()

    def stop(self) -> None:
        self.stop_event.set()
        self.buffer.fail(self.buffer.position()[0], "shutdown")
        with self._condition:
            self._condition.notify_all()

    def join(self, timeout: float = 12.0) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.warning("Inference worker is still finishing its bounded network operation.")

    def _next_snapshot(self, previous) -> Snapshot | None:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self.stop_event.is_set()
                    or (
                        self._snapshot is not None
                        and (self._snapshot.generation, self._snapshot.control_step) != previous
                    )
                ),
                timeout=0.1,
            )
            if self.stop_event.is_set() or self._snapshot is None:
                return None
            if (self._snapshot.generation, self._snapshot.control_step) == previous:
                return None
            return self._snapshot

    def _run(self) -> None:
        client = None
        reset_generation = None
        previous = None
        request_id = 0
        failures = 0
        try:
            while not self.stop_event.is_set():
                snapshot = self._next_snapshot(previous)
                if snapshot is None:
                    continue
                previous = (snapshot.generation, snapshot.control_step)
                if snapshot.generation != self.buffer.position()[0]:
                    continue
                try:
                    if client is None:
                        client = self.client_factory()
                        reset_generation = None
                        metadata = client.get_server_metadata()
                        if (
                            self.expected_model_path is not None
                            and metadata.get("model_path") != self.expected_model_path
                        ):
                            raise ValueError(
                                f"Server model mismatch: expected {self.expected_model_path!r}, "
                                f"received {metadata.get('model_path')!r}"
                            )
                        self.emit("connected", metadata=metadata)
                    if reset_generation != snapshot.generation:
                        client.reset(self.robo_name)
                        reset_generation = snapshot.generation
                        self.emit("server_reset", generation=reset_generation, task=snapshot.request["task"])
                        logger.info(
                            "服务端 reset 完成（generation=%s），任务：%s",
                            reset_generation,
                            snapshot.request["task"],
                        )
                        # Reset/handshake can take time: take a fresh snapshot before infer.
                        previous = None
                        continue
                    sent_time = time.monotonic()
                    if sent_time - snapshot.observation_time > self.max_observation_age_s:
                        self.buffer.fail(snapshot.generation, "observation_too_old")
                        self.emit("request_skipped", reason="observation_too_old")
                        continue
                    request_id += 1
                    request = RequestContext(
                        snapshot.generation,
                        request_id,
                        snapshot.observation_time,
                        snapshot.executed_steps,
                        snapshot.control_step,
                        sent_time,
                    )
                    self.emit("request_sent", **vars(request), task=snapshot.request["task"])
                    response = client.infer(snapshot.request)
                    received_time = time.monotonic()
                    if self.stop_event.is_set():
                        self.emit("response_discarded", reason="shutdown", **vars(request))
                        break
                    actions = validate_actions(response, self.chunk_length)
                    if received_time - snapshot.observation_time > self.max_observation_age_s:
                        self.buffer.fail(snapshot.generation, "response_observation_too_old")
                        accepted = False
                    else:
                        accepted = self.buffer.offer(request, actions, received_time)
                    if accepted:
                        failures = 0
                    self.emit(
                        "response",
                        **vars(request),
                        received_time=received_time,
                        request_duration_s=received_time - sent_time,
                        observation_age_s=received_time - snapshot.observation_time,
                        accepted=accepted,
                        server_timing=response.get("server_timing"),
                    )
                except Exception as exc:
                    failures += 1
                    retry_delay = min(
                        self.reconnect_delay_s * 2 ** min(failures - 1, 20), self.max_reconnect_delay_s
                    )
                    self.buffer.fail(snapshot.generation, f"{type(exc).__name__}: {exc}")
                    self.emit(
                        "network_or_action_error",
                        generation=snapshot.generation,
                        error=str(exc),
                        consecutive_failures=failures,
                        retry_delay_s=retry_delay,
                    )
                    logger.warning(
                        "LingBot request failed; motion queue cleared. Retry in %.1fs: %s", retry_delay, exc
                    )
                    if client is not None:
                        try:
                            client.close()
                        except Exception:
                            logger.debug("Error closing failed connection", exc_info=True)
                    client = None
                    reset_generation = None
                    self.stop_event.wait(retry_delay)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logger.debug("Error closing connection", exc_info=True)


def run_control_loop(
    robot,
    worker: InferenceWorker,
    *,
    fps: float = 25.0,
    dry_run: bool = True,
    max_duration_s: float = 0.0,
    gripper_min: float = 0.5,
    gripper_max: float = 1.0,
    gripper_execution_mode: str = "continuous",
    gripper_open_threshold: float = 0.6,
    gripper_close_threshold: float = 0.8,
    gripper_switch_confirm_steps: int = 3,
    gripper_open_confirm_steps: int | None = None,
    gripper_close_confirm_steps: int | None = None,
    grasp_guard_enabled: bool = False,
    grasp_require_contact: bool = True,
    grasp_freeze_tcp_while_closing: bool = True,
    grasp_block_lift_until_closed: bool = True,
    stop_before_grasp: bool = False,
    grasp_extra_descent_m: float = 0.0,
    grasp_descent_speed_m_s: float = 0.01,
    grasp_descent_timeout_s: float = 20.0,
    grasp_close_timeout_s: float = 2.0,
    gripper_status_max_age_s: float = 0.6,
    grasp_snapshot_dir: str | None = None,
    grasp_height_profile_path: str | None = None,
    grasp_height_gate_timeout_s: float = 5.0,
    poll_command: Callable = lambda: None,
    emit: Callable = lambda *args, **kwargs: None,
) -> None:
    """No network calls or repeated relative actions in the hardware loop."""
    period = 1.0 / fps
    start = time.monotonic()
    deadline = start
    previous_start = None
    moving = False
    control_step = 0
    gripper_filter = GripperExecutionFilter(
        gripper_execution_mode,
        gripper_min,
        gripper_max,
        gripper_open_threshold,
        gripper_close_threshold,
        gripper_switch_confirm_steps,
        gripper_open_confirm_steps,
        gripper_close_confirm_steps,
    )
    guard = (
        GraspExecutionGuard(
            gripper_max,
            grasp_close_timeout_s,
            gripper_status_max_age_s,
            require_contact=grasp_require_contact,
            freeze_tcp_while_closing=grasp_freeze_tcp_while_closing,
            block_lift_until_closed=grasp_block_lift_until_closed,
        )
        if grasp_guard_enabled and not dry_run
        else None
    )
    if grasp_guard_enabled and dry_run:
        emit("grasp_guard_skipped", reason="dry_run_has_no_physical_gripper_feedback")
    descent = (
        GraspDescentCompensation(grasp_extra_descent_m, grasp_descent_speed_m_s, grasp_descent_timeout_s)
        if grasp_extra_descent_m > 0 and guard is not None
        else None
    )
    if grasp_extra_descent_m > 0 and dry_run:
        emit("grasp_descent_skipped", reason="dry_run_has_no_motion_feedback")
    snapshots = ObservationSnapshots(grasp_snapshot_dir) if grasp_snapshot_dir else None
    height_gate = (
        CloseHeightGate(
            load_height_profile(grasp_height_profile_path),
            gripper_close_threshold,
            gripper_min,
            grasp_height_gate_timeout_s,
        )
        if guard is not None and grasp_height_profile_path
        else None
    )

    def snapshot(reason, observation, status):
        if snapshots is not None:
            path = snapshots.submit(reason, observation, task=worker.task, gripper_status=status)
            emit("grasp_snapshot", reason=reason, metadata_path=path, dropped=path is None)

    if not dry_run:
        robot.stop_motion()
    try:
        while not worker.stop_event.is_set():
            cycle_start = time.monotonic()
            if max_duration_s > 0 and cycle_start - start >= max_duration_s:
                logger.info("已达到 max_duration_s=%.1f 秒，正常退出。", max_duration_s)
                break
            command = poll_command()
            if command == "quit":
                break
            if command is not None:
                if descent is not None and descent.active:
                    logger.info("下探/闭爪补偿被任务切换或重置中断，停止推理并保持当前位置。")
                    emit("grasp_descent_interrupted", command=command, phase=descent.phase)
                    break
                worker.change_task(worker.task if command == "reset" else command)
                gripper_filter.reset_pending()
                if height_gate is not None:
                    height_gate.reset()
                if not dry_run:
                    robot.stop_motion()
                moving = False
            observation_time = time.monotonic()
            observation = robot.get_observation()
            status = robot.get_cached_gripper_status() if guard is not None else None
            if descent is not None:
                descent.observe_open(
                    status, gripper_filter.target, gripper_min, time.monotonic(), gripper_status_max_age_s
                )
            if guard is not None:
                try:
                    confirmed = guard.observe(status, time.monotonic())
                except RuntimeError as exc:
                    snapshot("grasp_failure", observation, status)
                    emit("grasp_failure", error=str(exc), phase=guard.phase, gripper_status=status)
                    raise
                if confirmed:
                    if descent is not None:
                        descent.close_confirmed()
                    contact_detected = status["gOBJ"] == 2
                    reason = "contact_confirmed" if contact_detected else "close_completed_without_contact"
                    snapshot(reason, observation, status)
                    # Held TCP increments are not a trajectory to replay after closing.
                    # Keep the closed filter target, clear old chunks and request a fresh observation.
                    worker.change_task(worker.task)
                    gripper_filter.reset_pending()
                    if not dry_run:
                        robot.stop_motion()
                    moving = False
                    if not contact_detected:
                        logger.warning(
                            "夹爪闭合完成但未检测到接触；grasp_require_contact=false，继续重新规划。"
                        )
                    emit(f"grasp_{reason}", gripper_status=status, replan=True)
            compensating = descent is not None and descent.active
            if not compensating:
                worker.publish(observation, observation_time, control_step)
            raw_action = None if compensating else worker.buffer.pop(time.monotonic())
            driver_action = None
            height_blocked = False
            if raw_action is not None or compensating:
                if compensating and descent.phase == "descending":
                    descent.require_open(status, time.monotonic(), gripper_min, gripper_status_max_age_s)
                driver_action = (
                    descent.action(
                        observation,
                        time.monotonic(),
                        period,
                        robot.config.max_tcp_delta,
                        robot.config.max_rotation_delta,
                        gripper_min,
                        gripper_max,
                    )
                    if compensating
                    else action_to_driver(
                        raw_action,
                        robot.config.max_tcp_delta,
                        robot.config.max_rotation_delta,
                        gripper_min,
                        gripper_max,
                    )
                )
                height_replan = False
                if height_gate is not None and not compensating:
                    if guard.phase == "approach":
                        try:
                            driver_action["gripper"], height_blocked, height_replan = height_gate.filter(
                                driver_action["gripper"],
                                float(observation["tcp.z"]),
                                worker.task,
                                time.monotonic(),
                            )
                        except RuntimeError as exc:
                            snapshot("height_gate_failure", observation, status)
                            emit("grasp_height_failure", error=str(exc), tcp_z=observation["tcp.z"])
                            raise
                        if height_blocked:
                            gripper_filter.reset_pending()
                            driver_action["eef.delta_z"] = min(0.0, driver_action["eef.delta_z"])
                        if height_replan:
                            snapshot("height_gate", observation, status)
                            worker.change_task(worker.task)
                            emit(
                                "grasp_height_rejected",
                                tcp_z=observation["tcp.z"],
                                allowed_max_z=height_gate.limit(worker.task),
                                replan=True,
                            )
                            for axis in "xyz":
                                driver_action[f"eef.delta_{axis}"] = 0.0
                                driver_action[f"eef.delta_q{axis}"] = 0.0
                            driver_action["eef.delta_qw"] = 1.0
                    else:
                        height_gate.reset()
                was_pending = gripper_filter.closing_pending
                if compensating:
                    pass  # Keep the debounced close intent; physical gripper stays open during descent.
                elif guard is not None and guard.phase == "closing":
                    # An older chunk's open prediction cannot cancel an unconfirmed physical close.
                    gripper_filter.reset_pending()
                    driver_action["gripper"] = gripper_filter.target
                else:
                    driver_action["gripper"] = gripper_filter.update(driver_action["gripper"])
                if gripper_filter.closing_pending and not was_pending:
                    snapshot("close_intent", observation, status)
                if (
                    stop_before_grasp
                    and driver_action["gripper"] == gripper_max
                    and (guard is None or guard.phase == "approach")
                    and not height_blocked
                ):
                    snapshot("stopped_before_grasp", observation, status)
                    emit(
                        "stopped_before_grasp",
                        observation_state=[float(observation[key]) for key in STATE_KEYS],
                        gripper_status=status,
                    )
                    worker.stop()
                    logger.info("已在首次确认闭爪之前停止；未下发闭爪或额外下探动作。")
                    break
                if (
                    descent is not None
                    and descent.phase == "ready"
                    and guard.phase == "approach"
                    and driver_action["gripper"] == gripper_max
                    and not height_blocked
                ):
                    descent.require_open(status, time.monotonic(), gripper_min, gripper_status_max_age_s)
                    descent.start(
                        observation, time.monotonic(), robot.config.min_tcp_z, robot.config.max_tcp_z
                    )
                    # Old model increments must not resume after a feedback-controlled extra movement.
                    worker.change_task(worker.task)
                    gripper_filter.reset_pending()
                    compensating = True
                    driver_action = descent.action(
                        observation,
                        time.monotonic(),
                        period,
                        robot.config.max_tcp_delta,
                        robot.config.max_rotation_delta,
                        gripper_min,
                        gripper_max,
                    )
                    snapshot("extra_descent_started", observation, status)
                    emit(
                        "grasp_descent_started",
                        distance_m=grasp_extra_descent_m,
                        start_z=float(observation["tcp.z"]),
                        target_position=descent.target_position.tolist(),
                    )
                if guard is not None:
                    previous_phase = guard.phase
                    driver_action = guard.apply(
                        driver_action, gripper_filter.closing_pending, time.monotonic()
                    )
                    if previous_phase != guard.phase:
                        snapshot(guard.phase, observation, status)
                        emit("grasp_phase", phase=guard.phase, gripper_status=status)
                if not dry_run:
                    robot.send_action(driver_action)
                if compensating:
                    if descent.phase == "descending" and driver_action["gripper"] == gripper_max:
                        descent.close_accepted(time.monotonic())
                        snapshot("extra_descent_completed", observation, status)
                        emit(
                            "grasp_descent_completed",
                            actual_z=float(observation["tcp.z"]),
                            target_z=float(descent.target_position[2]),
                            close_command_accepted=True,
                        )
                else:
                    worker.buffer.mark_executed()
                moving = True
            else:
                gripper_filter.reset_pending()
                if moving:
                    if not dry_run:
                        robot.stop_motion()
                    moving = False
                    emit("hold", reason=worker.buffer.status()["fault"] or "empty_or_expired_queue")
            end = time.monotonic()
            emit(
                "control",
                control_step=control_step,
                dry_run=dry_run,
                task=worker.task,
                control_period_s=None if previous_start is None else cycle_start - previous_start,
                control_work_s=end - cycle_start,
                observation_age_s=end - observation_time,
                observation_state=[float(observation[key]) for key in STATE_KEYS],
                gripper_object=int(observation.get("gripper.object", -1)),
                gripper_fault=int(observation.get("gripper.fault", -1)),
                grasp_phase=None if guard is None else guard.phase,
                grasp_descent_phase=None if descent is None else descent.phase,
                gripper_closing_pending=gripper_filter.closing_pending,
                gripper_status=status,
                grasp_height_blocked=height_blocked,
                grasp_close_max_z=None if height_gate is None else height_gate.limit(worker.task),
                proposed_action=None if raw_action is None else raw_action.tolist(),
                driver_action=driver_action,
                **worker.buffer.status(),
            )
            previous_start = cycle_start
            control_step += 1
            deadline += period
            # Skip missed ticks rather than sending a burst of relative increments.
            if end > deadline:
                missed = int((end - deadline) // period)
                emit("control_overrun", missed_ticks=missed, delay_s=end - deadline)
                # servoL may itself block for one whole period. Don't add another
                # full sleep for a small overrun, or 25 Hz would fall to 12.5 Hz.
                deadline = end
            worker.stop_event.wait(max(0.0, deadline - time.monotonic()))
    finally:
        try:
            if not dry_run:
                robot.stop_motion()
        finally:
            if snapshots is not None:
                snapshots.close()
