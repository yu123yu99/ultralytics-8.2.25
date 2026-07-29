"""Standby process lifecycle and heartbeat-driven takeover coordination."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from yolov8.core.experimental.coordination_config import load_coordination_settings
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.common.process_utils import prepare_subprocess_command


ProcessLauncher = Callable[[Sequence[str]], Any]


class HotMirrorManager:
    """Own a real standby process and emit one takeover after heartbeat loss."""

    def __init__(
        self,
        *,
        cfg: Any = None,
        bus: Any = None,
        launcher: ProcessLauncher | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = load_coordination_settings(cfg).hot_mirror
        self._bus = bus if bus is not None else event_bus
        self._launcher = launcher
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._process: Any = None
        self._takeover_completed = False
        self._last_sync_latency_seconds: float | None = None

        self.is_mirror_active = False
        self.last_heartbeat: float | None = None
        self.mirror_pid: int | None = None
        self.state_buffer: dict[str, Any] = {}

    @staticmethod
    def _normalize_command(command: Sequence[str]) -> tuple[str, ...]:
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
            raise TypeError("standby command must be a sequence of arguments")
        normalized = tuple(str(argument).strip() for argument in command)
        if not normalized or any(not argument for argument in normalized):
            raise ValueError("standby command must contain non-empty arguments")
        return normalized

    @staticmethod
    def _default_launcher(command: Sequence[str]) -> subprocess.Popen:
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        arguments = prepare_subprocess_command(command)
        return subprocess.Popen(  # noqa: S603 - executable resolved above
            arguments,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )

    def start_standby_mirror(self, command: Sequence[str] | None = None) -> int:
        """Launch the configured standby command and return its real PID."""
        resolved_command = self._normalize_command(
            command if command is not None else self._settings.standby_command
        )
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return int(self.mirror_pid)
            launcher = self._launcher if self._launcher is not None else self._default_launcher
            process = launcher(resolved_command)
            pid = getattr(process, "pid", None)
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                self._terminate_process(process)
                raise RuntimeError("standby launcher did not return a valid process PID")
            if process.poll() is not None:
                raise RuntimeError("standby process exited during startup")

            self._process = process
            self.mirror_pid = pid
            self.is_mirror_active = True
            self.last_heartbeat = self._clock()
            self._takeover_completed = False
            self.state_buffer = {}

        self._bus.publish(
            "MIRROR_STATUS",
            {"status": "standby_started", "mirror_pid": pid},
            sender="HotMirrorManager",
        )
        return pid

    def sync_state(self, current_perception: Mapping[str, Any]) -> None:
        """Publish an isolated state snapshot to the standby process contract."""
        if not isinstance(current_perception, Mapping):
            raise TypeError("current_perception must be a mapping")
        started_at = self._clock()
        with self._lock:
            if not self._is_process_alive_locked():
                raise RuntimeError("standby mirror is not active")
            snapshot = deepcopy(dict(current_perception))
            self.state_buffer = snapshot
            self.last_heartbeat = started_at
        self._bus.publish(
            "MIRROR_STATE_SYNC",
            {"mirror_pid": self.mirror_pid, "state": deepcopy(snapshot)},
            sender="HotMirrorManager",
        )
        with self._lock:
            self._last_sync_latency_seconds = max(0.0, self._clock() - started_at)

    def record_heartbeat(self) -> None:
        with self._lock:
            if not self._is_process_alive_locked():
                raise RuntimeError("standby mirror is not active")
            self.last_heartbeat = self._clock()

    def _is_process_alive_locked(self) -> bool:
        alive = self._process is not None and self._process.poll() is None
        if not alive:
            self.is_mirror_active = False
        return alive

    def detect_and_switch(self) -> bool:
        """Trigger takeover once when heartbeat age exceeds the configured limit."""
        with self._lock:
            if self._takeover_completed or not self._is_process_alive_locked():
                return False
            if self.last_heartbeat is None:
                return False
            if self._clock() - self.last_heartbeat <= self._settings.heartbeat_timeout_seconds:
                return False
        return self._execute_takeover()

    def _execute_takeover(self) -> bool:
        with self._lock:
            if self._takeover_completed or not self._is_process_alive_locked():
                return False
            takeover_event = {
                "old_pid": os.getpid(),
                "new_pid": self.mirror_pid,
                "recovered_state_items": len(self.state_buffer),
                "timestamp": self._clock(),
            }
            self._takeover_completed = True

        self._bus.publish(
            "SYSTEM_HOT_TAKEOVER",
            deepcopy(takeover_event),
            sender="HotMirrorManager",
        )
        self._bus.publish(
            "HEALTH_SYNC",
            {
                "status": "RECOVERED_BY_MIRROR",
                "mirror_pid": self.mirror_pid,
                "recovered_state_items": len(self.state_buffer),
            },
            sender="HotMirrorManager",
        )
        return True

    def _terminate_process(self, process: Any) -> None:
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=self._settings.shutdown_timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=self._settings.shutdown_timeout_seconds)

    def close(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            self.is_mirror_active = False
            self.mirror_pid = None
            self.last_heartbeat = None
        self._terminate_process(process)

    def get_mirror_status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._is_process_alive_locked()
            heartbeat_age = (
                None
                if self.last_heartbeat is None
                else max(0.0, self._clock() - self.last_heartbeat)
            )
            return {
                "mirror_ready": alive,
                "mirror_pid": self.mirror_pid if alive else None,
                "heartbeat_age_seconds": heartbeat_age,
                "sync_latency_seconds": self._last_sync_latency_seconds,
                "takeover_completed": self._takeover_completed,
                "state_items": len(self.state_buffer),
            }

    def __enter__(self) -> "HotMirrorManager":
        self.start_standby_mirror()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


hot_mirror = HotMirrorManager()


__all__ = ["HotMirrorManager", "ProcessLauncher", "hot_mirror"]
