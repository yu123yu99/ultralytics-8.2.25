"""Lifecycle ownership for optional services started beside the API server."""

from __future__ import annotations

import subprocess
import math
from dataclasses import dataclass, field
from typing import Any, Callable


StopCallback = Callable[[], Any]


@dataclass
class ApiAuxiliaryServices:
    logger: Any
    process_shutdown_timeout_sec: float
    _resources: list[tuple[str, StopCallback]] = field(default_factory=list)
    _closed: bool = False

    def __post_init__(self) -> None:
        timeout = self.process_shutdown_timeout_sec
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError(
                "api.auxiliary_shutdown_timeout_sec must be a positive number"
            )
        if not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError(
                "api.auxiliary_shutdown_timeout_sec must be a positive number"
            )
        self.process_shutdown_timeout_sec = float(timeout)

    def add(self, name: str, stop: StopCallback) -> None:
        if self._closed:
            raise RuntimeError("API auxiliary service registry is closed")
        if not callable(stop):
            raise TypeError("API auxiliary service stop callback must be callable")
        self._resources.append((name, stop))

    def add_process(self, name: str, process: Any) -> None:
        self.add(
            name,
            lambda: self._stop_process(process),
        )

    def close(self) -> bool:
        if self._closed:
            return True
        self._closed = True
        success = True
        while self._resources:
            name, stop = self._resources.pop()
            try:
                result = stop()
                if result is False:
                    success = False
                    self.logger.error(
                        "API auxiliary service did not stop cleanly: %s",
                        name,
                    )
            except Exception:
                success = False
                self.logger.error(
                    "API auxiliary service cleanup failed: %s",
                    name,
                    exc_info=True,
                )
        return success

    def _stop_process(self, process: Any) -> bool:
        if process is None or process.poll() is not None:
            return True
        process.terminate()
        try:
            process.wait(timeout=self.process_shutdown_timeout_sec)
            return True
        except subprocess.TimeoutExpired:
            self.logger.warning(
                "API auxiliary process did not terminate in time; killing it"
            )
            process.kill()
            process.wait(timeout=self.process_shutdown_timeout_sec)
            return process.poll() is not None

    def __enter__(self) -> "ApiAuxiliaryServices":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
