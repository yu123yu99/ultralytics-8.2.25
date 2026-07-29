from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable


def _finite_float(
    key: str,
    value: Any,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    valid = parsed >= 0.0 if allow_zero else parsed > 0.0
    if not math.isfinite(parsed) or not valid:
        qualifier = "zero or greater" if allow_zero else "greater than zero"
        raise ValueError(f"{key} must be {qualifier}")
    return parsed


def _positive_int(key: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer greater than zero")
    try:
        parsed = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be an integer greater than zero") from exc
    if not math.isfinite(numeric) or numeric != parsed or parsed < 1:
        raise ValueError(f"{key} must be an integer greater than zero")
    return parsed


@dataclass(frozen=True, slots=True)
class NotificationRuntimeConfig:
    worker_count: int
    queue_maxsize: int
    enqueue_timeout_sec: float
    shutdown_timeout_sec: float
    timeout_sec: float
    cooldown_min: float
    smtp_timeout_sec: float
    smtp_port: int

    @classmethod
    def from_getter(
        cls,
        getter: Callable[[str, Any], Any],
    ) -> "NotificationRuntimeConfig":
        smtp_port = _positive_int(
            "notification.smtp.port",
            getter("notification.smtp.port", 465),
        )
        if smtp_port > 65535:
            raise ValueError("notification.smtp.port must be <= 65535")
        return cls(
            worker_count=_positive_int(
                "notification.worker_count",
                getter("notification.worker_count", 4),
            ),
            queue_maxsize=_positive_int(
                "notification.queue_maxsize",
                getter("notification.queue_maxsize", 256),
            ),
            enqueue_timeout_sec=_finite_float(
                "notification.enqueue_timeout_sec",
                getter("notification.enqueue_timeout_sec", 0.1),
                allow_zero=True,
            ),
            shutdown_timeout_sec=_finite_float(
                "notification.shutdown_timeout_sec",
                getter("notification.shutdown_timeout_sec", 20.0),
            ),
            timeout_sec=_finite_float(
                "notification.timeout_sec",
                getter("notification.timeout_sec", 10.0),
            ),
            cooldown_min=_finite_float(
                "notification.cooldown_min",
                getter("notification.cooldown_min", 5.0),
                allow_zero=True,
            ),
            smtp_timeout_sec=_finite_float(
                "notification.smtp.timeout_sec",
                getter("notification.smtp.timeout_sec", 15.0),
            ),
            smtp_port=smtp_port,
        )

    @property
    def dispatcher_signature(self) -> tuple[int, int, float, float]:
        return (
            self.worker_count,
            self.queue_maxsize,
            self.enqueue_timeout_sec,
            self.shutdown_timeout_sec,
        )


@dataclass(frozen=True, slots=True)
class NotificationDispatchTask:
    run: Callable[[], bool]
    fail: Callable[[str], None]


class NotificationDispatcher:
    """Bounded fixed-worker dispatcher with explicit graceful shutdown."""

    _SENTINEL = object()

    def __init__(self, config: NotificationRuntimeConfig) -> None:
        self._config = config
        self._queue: queue.Queue[NotificationDispatchTask | object] = queue.Queue(
            maxsize=config.queue_maxsize
        )
        self._state_lock = threading.Lock()
        self._pending_condition = threading.Condition()
        self._accepting = True
        self._stop_signaled = False
        self._pending_tasks = 0
        self._active_tasks = 0
        self._accepted_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._rejected_tasks = 0
        self._worker_errors = 0
        self._last_error = ""
        self._workers: list[threading.Thread] = []

    def submit(self, task: NotificationDispatchTask) -> bool:
        with self._state_lock:
            if not self._accepting:
                self._rejected_tasks += 1
                return False
            self._ensure_workers_locked()
            with self._pending_condition:
                self._pending_tasks += 1
            try:
                self._queue.put(
                    task,
                    timeout=self._config.enqueue_timeout_sec,
                )
            except queue.Full:
                with self._pending_condition:
                    self._pending_tasks -= 1
                    self._pending_condition.notify_all()
                self._rejected_tasks += 1
                return False
            self._accepted_tasks += 1
            return True

    def close(self, timeout_sec: float | None = None) -> bool:
        timeout = (
            self._config.shutdown_timeout_sec
            if timeout_sec is None
            else max(float(timeout_sec), 0.0)
        )
        deadline = time.monotonic() + timeout
        with self._state_lock:
            self._accepting = False

        with self._pending_condition:
            while self._pending_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._pending_condition.wait(timeout=remaining)

        with self._state_lock:
            if not self._stop_signaled:
                self._stop_signaled = True
                for _worker in self._workers:
                    self._queue.put_nowait(self._SENTINEL)

        for worker in self._workers:
            remaining = max(deadline - time.monotonic(), 0.0)
            worker.join(timeout=remaining)
        return not any(worker.is_alive() for worker in self._workers)

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock, self._pending_condition:
            return {
                "accepting": self._accepting,
                "pending_tasks": self._pending_tasks,
                "queued_tasks": max(self._pending_tasks - self._active_tasks, 0),
                "active_tasks": self._active_tasks,
                "accepted_tasks": self._accepted_tasks,
                "completed_tasks": self._completed_tasks,
                "failed_tasks": self._failed_tasks,
                "rejected_tasks": self._rejected_tasks,
                "worker_errors": self._worker_errors,
                "last_error": self._last_error,
                "live_workers": sum(worker.is_alive() for worker in self._workers),
                "worker_count": self._config.worker_count,
                "queue_maxsize": self._queue.maxsize,
            }

    def _ensure_workers_locked(self) -> None:
        if self._workers:
            return
        self._workers = [
            threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name=f"NotificationWorker-{index + 1}",
            )
            for index in range(self._config.worker_count)
        ]
        for worker in self._workers:
            worker.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._SENTINEL:
                self._queue.task_done()
                return
            task = item
            with self._pending_condition:
                self._active_tasks += 1
            failed = False
            try:
                failed = not bool(task.run())
            except Exception as exc:
                failed = True
                with self._state_lock:
                    self._worker_errors += 1
                    self._last_error = str(exc)
                try:
                    task.fail(str(exc))
                except Exception as callback_exc:
                    with self._state_lock:
                        self._worker_errors += 1
                        self._last_error = str(callback_exc)
            finally:
                with self._state_lock:
                    self._completed_tasks += 1
                    if failed:
                        self._failed_tasks += 1
                with self._pending_condition:
                    self._active_tasks -= 1
                    self._pending_tasks -= 1
                    self._pending_condition.notify_all()
                self._queue.task_done()


__all__ = [
    "NotificationDispatcher",
    "NotificationDispatchTask",
    "NotificationRuntimeConfig",
]
