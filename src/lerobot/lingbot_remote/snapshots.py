"""Bounded asynchronous RGB/state snapshots for diagnosing grasp transitions."""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .adapter import STATE_KEYS

logger = logging.getLogger(__name__)


class ObservationSnapshots:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._slots = threading.BoundedSemaphore(2)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grasp-snapshot")

    def submit(self, reason: str, observation: dict, **metadata) -> str | None:
        if not self._slots.acquire(blocking=False):
            return None
        try:
            stem = self.directory / f"{time.time_ns()}_{reason}"
            images = {name: observation[name].copy() for name in ("camera_global", "camera_wrist")}
            payload = {
                "reason": reason,
                "observation.state": [float(observation[key]) for key in STATE_KEYS],
                "state_names": STATE_KEYS,
                **metadata,
            }
            self._executor.submit(self._write, stem, images, payload)
            return str(stem.with_suffix(".json"))
        except BaseException:
            self._slots.release()
            raise

    def _write(self, stem, images, payload):
        try:
            from PIL import Image

            payload["images"] = {}
            for name, image in images.items():
                path = stem.parent / f"{stem.name}_{name}.png"
                Image.fromarray(image).save(path)
                payload["images"][name] = str(path)
            stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
        except Exception:
            logger.exception("Failed to save grasp snapshot %s", stem)
        finally:
            self._slots.release()

    def close(self):
        self._executor.shutdown(wait=True)
