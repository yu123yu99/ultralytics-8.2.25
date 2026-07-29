"""Thread-safe task scheduling with delays, dependencies, retries, and priorities."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from itertools import count
from queue import Empty, Full, PriorityQueue
from typing import Any, Callable, Dict, List, Optional

from yolov8.utils.common.task_scheduler_config import TaskSchedulerSettings


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
}


@dataclass
class Task:
    task_id: str
    name: str
    func: Callable[..., Any]
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    schedule_time: Optional[datetime] = None
    interval: Optional[timedelta] = None
    max_retries: int = 0
    retry_delay: float = 1.0
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0
    _queued: bool = field(default=False, repr=False)
    _sequence: int = field(default=0, repr=False)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_number(
    value: Any,
    name: str,
    *,
    allow_zero: bool,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be a finite number")
    if normalized < 0 or (not allow_zero and normalized == 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} finite number")
    return normalized


class TaskScheduler:
    """Schedule independent or dependent callable tasks on worker threads."""

    def __init__(
        self,
        max_workers: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        *,
        max_queue_size: Optional[int] = None,
        config: Any = None,
        settings: Optional[TaskSchedulerSettings] = None,
    ) -> None:
        if settings is not None and not isinstance(settings, TaskSchedulerSettings):
            raise TypeError("settings must be a TaskSchedulerSettings instance")
        self.settings = settings or TaskSchedulerSettings.from_config(config)
        self.max_workers = _positive_integer(
            self.settings.default_max_workers
            if max_workers is None
            else max_workers,
            "max_workers",
        )
        self.max_queue_size = _positive_integer(
            self.settings.default_max_queue_size
            if max_queue_size is None
            else max_queue_size,
            "max_queue_size",
        )
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        self.tasks: Dict[str, Task] = {}
        self.task_dependencies: Dict[str, List[str]] = {}
        self.task_priorities: Dict[str, int] = {}
        self.task_queue: PriorityQueue[tuple[int, int, str]] = PriorityQueue(
            self.max_queue_size
        )

        self.workers: List[threading.Thread] = []
        self.scheduler_thread: Optional[threading.Thread] = None
        self.is_running = False
        self._closed = False
        self._stop_event = threading.Event()
        self._scheduler_wakeup = threading.Event()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._sequence = count()
        self._pending_runs = 0
        self._active_runs = 0

        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0
        self._successful_runs = 0
        self._failed_attempts = 0
        self._retry_attempts = 0
        self._worker_errors = 0

    def start(self) -> None:
        """Start workers and the dispatcher exactly once."""
        with self._lock:
            if self.is_running:
                return
            if self._closed:
                raise RuntimeError("Task scheduler cannot be restarted after stop()")

            self.is_running = True
            self._stop_event.clear()
            self._scheduler_wakeup.clear()
            self.workers = [
                threading.Thread(
                    target=self._worker_loop,
                    name=f"TaskWorker-{index}",
                    daemon=True,
                )
                for index in range(self.max_workers)
            ]
            self.scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                name="TaskScheduler",
                daemon=True,
            )
            for worker in self.workers:
                worker.start()
            self.scheduler_thread.start()
            self._scheduler_wakeup.set()

        self.logger.info(
            "Task scheduler started with %s worker(s)",
            self.max_workers,
        )

    def submit(
        self,
        name: str,
        func: Callable[..., Any],
        args: tuple = (),
        kwargs: Optional[dict] = None,
        delay: Optional[float] = None,
        schedule_time: Optional[datetime] = None,
        interval: Optional[float] = None,
        max_retries: int = 0,
        retry_delay: Optional[float] = None,
        priority: int = 0,
        dependencies: Optional[Sequence[str]] = None,
    ) -> str:
        """Create a task and wake the dispatcher."""
        normalized_name = self._validate_name(name)
        if not callable(func):
            raise TypeError("func must be callable")
        normalized_args = self._normalize_args(args)
        normalized_kwargs = self._normalize_kwargs(kwargs)
        normalized_delay = self._optional_delay(delay)
        if schedule_time is not None and not isinstance(schedule_time, datetime):
            raise TypeError("schedule_time must be a datetime or None")
        if normalized_delay is not None and schedule_time is not None:
            raise ValueError("delay and schedule_time are mutually exclusive")
        normalized_interval = self._optional_interval(interval)
        normalized_retries = _non_negative_integer(max_retries, "max_retries")
        normalized_retry_delay = _finite_number(
            self.settings.default_retry_delay_seconds
            if retry_delay is None
            else retry_delay,
            "retry_delay",
            allow_zero=True,
        )
        normalized_priority = self._validate_priority(priority)
        normalized_dependencies = self._normalize_dependencies(dependencies)

        if normalized_delay is not None:
            schedule_time = datetime.now() + timedelta(seconds=normalized_delay)

        task_id = str(uuid.uuid4())
        task = Task(
            task_id=task_id,
            name=normalized_name,
            func=func,
            args=normalized_args,
            kwargs=normalized_kwargs,
            schedule_time=schedule_time,
            interval=normalized_interval,
            max_retries=normalized_retries,
            retry_delay=normalized_retry_delay,
            _sequence=next(self._sequence),
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("Task scheduler is closed")
            if not self._dependencies_exist_locked(
                task_id,
                normalized_dependencies,
            ):
                raise ValueError("dependencies must reference existing tasks")
            self.tasks[task_id] = task
            self.task_dependencies[task_id] = list(normalized_dependencies)
            self.task_priorities[task_id] = normalized_priority
            self._total_tasks += 1
            self._condition.notify_all()
            self._scheduler_wakeup.set()

        self.logger.info("Task submitted: %s (ID: %s)", normalized_name, task_id)
        return task_id

    @staticmethod
    def _validate_name(name: Any) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        return name.strip()

    @staticmethod
    def _normalize_args(args: Any) -> tuple:
        if args is None:
            return ()
        if not isinstance(args, (tuple, list)):
            raise TypeError("args must be a tuple or list")
        return tuple(args)

    @staticmethod
    def _normalize_kwargs(kwargs: Any) -> dict:
        if kwargs is None:
            return {}
        if not isinstance(kwargs, Mapping):
            raise TypeError("kwargs must be a mapping")
        return dict(kwargs)

    @staticmethod
    def _optional_delay(delay: Any) -> Optional[float]:
        if delay is None:
            return None
        return _finite_number(delay, "delay", allow_zero=True)

    @staticmethod
    def _optional_interval(interval: Any) -> Optional[timedelta]:
        if interval is None:
            return None
        seconds = _finite_number(interval, "interval", allow_zero=False)
        return timedelta(seconds=seconds)

    @staticmethod
    def _validate_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("priority must be an integer")
        return priority

    @staticmethod
    def _normalize_dependencies(
        dependencies: Optional[Sequence[str]],
    ) -> tuple[str, ...]:
        if dependencies is None:
            return ()
        if isinstance(dependencies, (str, bytes)) or not isinstance(
            dependencies,
            Sequence,
        ):
            raise TypeError("dependencies must be a sequence of task IDs")
        normalized: list[str] = []
        seen: set[str] = set()
        for dependency in dependencies:
            if not isinstance(dependency, str) or not dependency:
                raise ValueError("dependency IDs must be non-empty strings")
            if dependency not in seen:
                normalized.append(dependency)
                seen.add(dependency)
        return tuple(normalized)

    def set_task_dependencies(
        self,
        task_id: str,
        dependencies: Sequence[str],
    ) -> bool:
        """Replace dependencies while a task is still unqueued."""
        normalized = self._normalize_dependencies(dependencies)
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                self.logger.warning("Task does not exist: %s", task_id)
                return False
            if task.status is not TaskStatus.PENDING or task._queued:
                self.logger.warning(
                    "Dependencies cannot be changed after a task is queued: %s",
                    task_id,
                )
                return False
            if not self._dependencies_exist_locked(task_id, normalized):
                self.logger.warning("Task dependencies are invalid: %s", task_id)
                return False

            original = self.task_dependencies.get(task_id, [])
            self.task_dependencies[task_id] = list(normalized)
            if self._has_dependency_cycle_locked(task_id):
                self.task_dependencies[task_id] = original
                self.logger.warning("Task dependency cycle rejected: %s", task_id)
                return False
            self._scheduler_wakeup.set()
            self._condition.notify_all()
        return True

    def _dependencies_exist_locked(
        self,
        task_id: str,
        dependencies: Sequence[str],
    ) -> bool:
        for dependency_id in dependencies:
            if dependency_id == task_id:
                return False
            dependency = self.tasks.get(dependency_id)
            if dependency is None or dependency.interval is not None:
                return False
        return True

    def _has_dependency_cycle_locked(self, task_id: str) -> bool:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> bool:
            if node_id in visiting:
                return True
            if node_id in visited:
                return False
            visiting.add(node_id)
            for dependency_id in self.task_dependencies.get(node_id, []):
                if visit(dependency_id):
                    return True
            visiting.remove(node_id)
            visited.add(node_id)
            return False

        return visit(task_id)

    def set_task_priority(self, task_id: str, priority: int) -> bool:
        """Set priority while a task is still unqueued."""
        normalized = self._validate_priority(priority)
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                self.logger.warning("Task does not exist: %s", task_id)
                return False
            if task.status is not TaskStatus.PENDING or task._queued:
                self.logger.warning(
                    "Priority cannot be changed after a task is queued: %s",
                    task_id,
                )
                return False
            self.task_priorities[task_id] = normalized
            self._scheduler_wakeup.set()
        return True

    def _check_task_dependencies(self, task_id: str) -> bool:
        """Return whether all dependencies completed successfully."""
        with self._lock:
            state, _ = self._dependency_state_locked(task_id)
            return state == "ready"

    def _dependency_state_locked(self, task_id: str) -> tuple[str, Optional[str]]:
        for dependency_id in self.task_dependencies.get(task_id, []):
            dependency = self.tasks.get(dependency_id)
            if dependency is None:
                return "failed", f"Dependency does not exist: {dependency_id}"
            if dependency.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return (
                    "failed",
                    f"Dependency {dependency_id} ended as {dependency.status.value}",
                )
            if dependency.status is not TaskStatus.COMPLETED:
                return "waiting", None
        return "ready", None

    def cancel(self, task_id: str) -> bool:
        """Cancel a pending task without interrupting running callables."""
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None or task.status is not TaskStatus.PENDING:
                return False
            self._cancel_task_locked(task, "Task cancelled")
            self._scheduler_wakeup.set()
            self._condition.notify_all()
        self.logger.info("Task cancelled: %s (ID: %s)", task.name, task_id)
        return True

    def _cancel_task_locked(self, task: Task, reason: str) -> None:
        task.status = TaskStatus.CANCELLED
        task.error = reason
        task.completed_at = datetime.now()
        self._cancelled_tasks += 1

    def get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self.tasks.get(task_id)

    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[Task]:
        if status is not None and not isinstance(status, TaskStatus):
            raise TypeError("status must be a TaskStatus or None")
        with self._lock:
            tasks = list(self.tasks.values())
            if status is None:
                return tasks
            return [task for task in tasks if task.status is status]

    def wait_for_task(
        self,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> bool:
        deadline = self._deadline(timeout)
        with self._condition:
            while True:
                task = self.tasks.get(task_id)
                if task is None:
                    return False
                if task.status in TERMINAL_STATUSES:
                    return True
                remaining = self._remaining(deadline)
                if remaining == 0:
                    return False
                self._condition.wait(remaining)

    def wait_for_all(self, timeout: Optional[float] = None) -> bool:
        deadline = self._deadline(timeout)
        with self._condition:
            while any(
                task.status not in TERMINAL_STATUSES for task in self.tasks.values()
            ):
                remaining = self._remaining(deadline)
                if remaining == 0:
                    return False
                self._condition.wait(remaining)
            return True

    @staticmethod
    def _deadline(timeout: Optional[float]) -> Optional[float]:
        if timeout is None:
            return None
        normalized = _finite_number(timeout, "timeout", allow_zero=True)
        return time.monotonic() + normalized

    @staticmethod
    def _remaining(deadline: Optional[float]) -> Optional[float]:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def _scheduler_loop(self) -> None:
        while True:
            self._scheduler_wakeup.clear()
            with self._lock:
                if not self.is_running:
                    return
            try:
                timeout = self._dispatch_ready_tasks()
            except BaseException as exc:
                with self._lock:
                    self._worker_errors += 1
                self.logger.error(
                    "Task scheduler loop failed: %s",
                    exc,
                    exc_info=True,
                )
                timeout = self.settings.scheduler_poll_interval_seconds
            if self._stop_event.is_set():
                return
            self._scheduler_wakeup.wait(timeout)

    def _dispatch_ready_tasks(self) -> float:
        next_due: Optional[float] = None
        candidates: list[Task] = []
        with self._lock:
            if not self.is_running:
                return 0.0
            for task in self.tasks.values():
                if task.status is not TaskStatus.PENDING or task._queued:
                    continue
                dependency_state, dependency_error = (
                    self._dependency_state_locked(task.task_id)
                )
                if dependency_state == "failed":
                    self._fail_dependency_locked(task, dependency_error or "")
                    continue
                if dependency_state == "waiting":
                    continue

                seconds_until_due = self._seconds_until(task.schedule_time)
                if seconds_until_due > 0:
                    next_due = (
                        seconds_until_due
                        if next_due is None
                        else min(next_due, seconds_until_due)
                    )
                    continue
                candidates.append(task)

            candidates.sort(
                key=lambda task: (
                    -self.task_priorities.get(task.task_id, 0),
                    task._sequence,
                )
            )
            for task in candidates:
                try:
                    self.task_queue.put_nowait(
                        (
                            -self.task_priorities.get(task.task_id, 0),
                            task._sequence,
                            task.task_id,
                        )
                    )
                except Full:
                    break
                task._queued = True
                self._pending_runs += 1
            self._condition.notify_all()

        poll_interval = self.settings.scheduler_poll_interval_seconds
        if next_due is None:
            return poll_interval
        return min(poll_interval, next_due)

    @staticmethod
    def _seconds_until(schedule_time: Optional[datetime]) -> float:
        if schedule_time is None:
            return 0.0
        timezone = (
            schedule_time.tzinfo
            if schedule_time.tzinfo is not None
            and schedule_time.utcoffset() is not None
            else None
        )
        return max(0.0, (schedule_time - datetime.now(timezone)).total_seconds())

    def _fail_dependency_locked(self, task: Task, error: str) -> None:
        task.status = TaskStatus.FAILED
        task.error = error
        task.completed_at = datetime.now()
        self._failed_tasks += 1
        self._condition.notify_all()
        self._scheduler_wakeup.set()

    def _worker_loop(self) -> None:
        while True:
            try:
                entry = self.task_queue.get(
                    timeout=self.settings.worker_poll_interval_seconds
                )
            except Empty:
                with self._lock:
                    if self._closed:
                        return
                continue

            task: Optional[Task] = None
            counted = False
            started = False
            try:
                _, _, task_id = entry
                with self._lock:
                    task = self.tasks.get(task_id)
                    if task is None or not task._queued:
                        continue
                    counted = True
                    task._queued = False
                    if task.status is TaskStatus.CANCELLED:
                        continue
                    if task.status is not TaskStatus.PENDING:
                        continue
                    task.status = TaskStatus.RUNNING
                    task.started_at = datetime.now()
                    task.completed_at = None
                    task.result = None
                    task.error = None
                    self._active_runs += 1
                    started = True
                    self._condition.notify_all()
                self._execute_task(task)
            except BaseException as exc:
                self._record_worker_error(task, exc)
            finally:
                with self._lock:
                    if started:
                        self._active_runs -= 1
                    if counted and self._pending_runs > 0:
                        self._pending_runs -= 1
                    self._condition.notify_all()
                self.task_queue.task_done()

    def _execute_task(self, task: Task) -> None:
        try:
            result = task.func(*task.args, **task.kwargs)
        except BaseException as exc:
            with self._lock:
                retrying = self._finish_failure_locked(task, exc)
            if retrying:
                self.logger.warning(
                    "Task failed and will retry: %s (ID: %s): %s",
                    task.name,
                    task.task_id,
                    exc,
                )
            else:
                self.logger.error(
                    "Task failed: %s (ID: %s): %s",
                    task.name,
                    task.task_id,
                    exc,
                )
            return

        with self._lock:
            self._finish_success_locked(task, result)
        self.logger.info("Task completed: %s (ID: %s)", task.name, task.task_id)

    def _finish_success_locked(self, task: Task, result: Any) -> None:
        task.result = result
        task.error = None
        task.retry_count = 0
        self._successful_runs += 1
        if task.interval is not None and not self._closed:
            task.status = TaskStatus.PENDING
            task.schedule_time = datetime.now() + task.interval
            task.started_at = None
            task.completed_at = None
            self._scheduler_wakeup.set()
        else:
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            self._completed_tasks += 1
        self._condition.notify_all()

    def _finish_failure_locked(self, task: Task, exc: BaseException) -> bool:
        task.error = str(exc) or type(exc).__name__
        task.retry_count += 1
        self._failed_attempts += 1
        if task.retry_count <= task.max_retries and not self._closed:
            task.status = TaskStatus.PENDING
            task.schedule_time = datetime.now() + timedelta(
                seconds=task.retry_delay
            )
            task.started_at = None
            task.completed_at = None
            self._retry_attempts += 1
            self._scheduler_wakeup.set()
            self._condition.notify_all()
            return True

        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now()
        self._failed_tasks += 1
        self._condition.notify_all()
        self._scheduler_wakeup.set()
        return False

    def _record_worker_error(
        self,
        task: Optional[Task],
        exc: BaseException,
    ) -> None:
        with self._lock:
            self._worker_errors += 1
            if task is not None and task.status is TaskStatus.RUNNING:
                task.error = str(exc) or type(exc).__name__
                task.status = TaskStatus.FAILED
                task.completed_at = datetime.now()
                self._failed_tasks += 1
                self._scheduler_wakeup.set()
                self._condition.notify_all()
        self.logger.error("Task worker failed: %s", exc, exc_info=True)

    def stop(
        self,
        wait: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """Close the scheduler and return whether all threads stopped."""
        if not isinstance(wait, bool):
            raise TypeError("wait must be a bool")
        shutdown_timeout = (
            self.settings.shutdown_timeout_seconds
            if timeout is None
            else _finite_number(timeout, "timeout", allow_zero=True)
        )
        deadline = time.monotonic() + shutdown_timeout
        current_thread = threading.current_thread()

        with self._lock:
            drain_queued = wait and current_thread not in self.workers
            if not self._closed:
                self._closed = True
                self.is_running = False
                self._stop_event.set()
                self._scheduler_wakeup.set()
                self._cancel_pending_locked(include_queued=not drain_queued)
                self._condition.notify_all()
            scheduler_thread = self.scheduler_thread
            workers = list(self.workers)

        if wait and scheduler_thread is not None and scheduler_thread is not current_thread:
            scheduler_thread.join(self._remaining(deadline))

        if drain_queued:
            with self._condition:
                while self._pending_runs > 0:
                    remaining = self._remaining(deadline)
                    if remaining == 0:
                        break
                    self._condition.wait(remaining)
            with self._lock:
                if self._pending_runs > 0:
                    self._cancel_pending_locked(include_queued=True)

        if wait:
            for worker in workers:
                if worker is current_thread:
                    continue
                worker.join(self._remaining(deadline))

        scheduler_alive = (
            scheduler_thread is not None and scheduler_thread.is_alive()
        )
        workers_alive = any(worker.is_alive() for worker in workers)
        stopped = not scheduler_alive and not workers_alive
        self.logger.info("Task scheduler stopped (complete=%s)", stopped)
        return stopped

    def _cancel_pending_locked(self, *, include_queued: bool) -> None:
        for task in self.tasks.values():
            if task.status is not TaskStatus.PENDING:
                continue
            if task._queued and not include_queued:
                continue
            self._cancel_task_locked(task, "Task cancelled during scheduler stop")
        self._scheduler_wakeup.set()
        self._condition.notify_all()

    close = stop

    def cleanup_completed_tasks(self, max_tasks: Optional[int] = None) -> int:
        """Remove old terminal task records that no live task depends on."""
        retention = (
            self.max_workers * self.settings.history_retention_multiplier
            if max_tasks is None
            else _non_negative_integer(max_tasks, "max_tasks")
        )
        with self._lock:
            live_ids = {
                task.task_id
                for task in self.tasks.values()
                if task.status not in TERMINAL_STATUSES
            }
            protected = {
                dependency_id
                for task_id, dependencies in self.task_dependencies.items()
                if task_id in live_ids
                for dependency_id in dependencies
            }
            removable = [
                task
                for task in self.tasks.values()
                if task.status in TERMINAL_STATUSES
                and task.task_id not in protected
                and not task._queued
            ]
            removable.sort(
                key=lambda task: task.completed_at or task.created_at,
                reverse=True,
            )
            removed_ids = {
                task.task_id for task in removable[retention:]
            }
            for task_id in removed_ids:
                self.tasks.pop(task_id, None)
                self.task_dependencies.pop(task_id, None)
                self.task_priorities.pop(task_id, None)
            for task_id, dependencies in self.task_dependencies.items():
                self.task_dependencies[task_id] = [
                    dependency_id
                    for dependency_id in dependencies
                    if dependency_id not in removed_ids
                ]
            return len(removed_ids)

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            status_counts = {
                status: sum(
                    task.status is status for task in self.tasks.values()
                )
                for status in TaskStatus
            }
            return {
                "total_tasks": self._total_tasks,
                "completed_tasks": self._completed_tasks,
                "failed_tasks": self._failed_tasks,
                "cancelled_tasks": self._cancelled_tasks,
                "pending_tasks": status_counts[TaskStatus.PENDING],
                "running_tasks": status_counts[TaskStatus.RUNNING],
                "stored_tasks": len(self.tasks),
                "successful_runs": self._successful_runs,
                "failed_attempts": self._failed_attempts,
                "retry_attempts": self._retry_attempts,
                "worker_errors": self._worker_errors,
                "queued_runs": self._pending_runs,
                "active_runs": self._active_runs,
                "is_running": self.is_running,
                "is_closed": self._closed,
                "scheduler_thread_alive": bool(
                    self.scheduler_thread
                    and self.scheduler_thread.is_alive()
                ),
                "worker_threads_alive": sum(
                    worker.is_alive() for worker in self.workers
                ),
            }

    def reset_statistics(self) -> None:
        with self._lock:
            self._total_tasks = 0
            self._completed_tasks = 0
            self._failed_tasks = 0
            self._cancelled_tasks = 0
            self._successful_runs = 0
            self._failed_attempts = 0
            self._retry_attempts = 0
            self._worker_errors = 0
        self.logger.info("Task scheduler statistics reset")

    def __enter__(self) -> "TaskScheduler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop(wait=True)
        return False


def create_task_scheduler(
    max_workers: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
    *,
    max_queue_size: Optional[int] = None,
    config: Any = None,
    settings: Optional[TaskSchedulerSettings] = None,
) -> TaskScheduler:
    return TaskScheduler(
        max_workers=max_workers,
        logger=logger,
        max_queue_size=max_queue_size,
        config=config,
        settings=settings,
    )


__all__ = [
    "Task",
    "TaskScheduler",
    "TaskStatus",
    "create_task_scheduler",
]
