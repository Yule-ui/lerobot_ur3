"""One pending response and a queue aligned by successfully executed control steps."""

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RequestContext:
    generation: int
    request_id: int
    observation_time: float
    executed_steps: int
    control_step: int
    sent_time: float


class ActionBuffer:
    def __init__(self, max_chunk_age_s: float = 2.5):
        self._lock = threading.Lock()
        self.generation = 0
        self.executed_steps = 0
        self._queue = deque()
        self._pending = None
        self._observation_time = None
        self._request_id = None
        self._last_request_id = -1
        self.max_chunk_age_s = max_chunk_age_s
        self.fault = None
        self.dropped = {"alignment": 0, "expired": 0, "replaced": 0, "old_generation": 0, "reset": 0}

    def reset(self) -> int:
        with self._lock:
            self.generation += 1
            self.executed_steps = 0
            self.dropped["reset"] += len(self._queue)
            if self._pending is not None:
                self.dropped["reset"] += len(self._pending[1])
            self._queue.clear()
            self._pending = None
            self._observation_time = None
            self._request_id = None
            self._last_request_id = -1
            self.fault = None
            return self.generation

    def position(self) -> tuple[int, int]:
        with self._lock:
            return self.generation, self.executed_steps

    def offer(self, request: RequestContext, actions: np.ndarray, received_time: float) -> bool:
        with self._lock:
            if request.generation != self.generation:
                self.dropped["old_generation"] += len(actions)
                return False
            if request.request_id <= self._last_request_id:
                return False
            self._last_request_id = request.request_id
            if self._pending is not None:
                self.dropped["replaced"] += len(self._pending[1])
            self._pending = (request, actions.copy(), received_time)
            self.fault = None
            return True

    def fail(self, generation: int, reason: str) -> None:
        with self._lock:
            if generation != self.generation:
                return
            self.dropped["replaced"] += len(self._queue)
            if self._pending is not None:
                self.dropped["replaced"] += len(self._pending[1])
            self._queue.clear()
            self._pending = None
            self.fault = reason

    def pop(self, now: float) -> np.ndarray | None:
        # Only the control thread consumes responses, at the boundary between actions.
        with self._lock:
            if self._pending is not None:
                request, actions, _ = self._pending
                self._pending = None
                age = now - request.observation_time
                if age > self.max_chunk_age_s:
                    self.dropped["expired"] += len(actions)
                    self._queue.clear()
                else:
                    consumed = max(0, self.executed_steps - request.executed_steps)
                    skipped = min(consumed, len(actions))
                    self.dropped["alignment"] += skipped
                    self.dropped["replaced"] += len(self._queue)
                    self._queue = deque(actions[skipped:])
                    self._observation_time = request.observation_time
                    self._request_id = request.request_id
            if self._queue and now - self._observation_time > self.max_chunk_age_s:
                self.dropped["expired"] += len(self._queue)
                self._queue.clear()
            return self._queue.popleft() if self._queue else None

    def mark_executed(self) -> None:
        # Call only after a successful send_action (or a simulated dry-run action).
        with self._lock:
            self.executed_steps += 1

    def status(self) -> dict:
        with self._lock:
            return {
                "generation": self.generation,
                "executed_steps": self.executed_steps,
                "queue_length": len(self._queue),
                "active_request_id": self._request_id,
                "dropped": dict(self.dropped),
                "fault": self.fault,
            }
