"""Thread-safe bounded priority queue for in-process callable tasks."""

from __future__ import annotations

import itertools
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral, Real
from queue import Empty, Full, PriorityQueue
from typing import Any, Callable, Dict, List, Optional

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.common.task_queue_config import TaskQueueSettings


class TaskPriority(Enum):
    """Lower numeric values run first."""

    LOW = 3
    NORMAL = 2
    HIGH = 1
    CRITICAL = 0


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    task_id: str
    func: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    max_retries: int = 0
    timeout: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    retry_count: int = 0
    _pending_accounted: bool = field(default=True, repr=False)


class TaskQueue:
    """Execute bounded priority tasks with retries and observable shutdown."""

    _SENTINEL_ID = "__task_queue_stop__"

    def __init__(
        self,
        max_workers: int | None = None,
        max_queue_size: int | None = None,
        logger=None,
        *,
        config: Any = None,
    ) -> None:
        self.settings = TaskQueueSettings.from_config(config)
        self.max_workers = self._positive_integer(
            "max_workers",
            self.settings.default_max_workers
            if max_workers is None
            else max_workers,
        )
        self.max_queue_size = self._positive_integer(
            "max_queue_size",
            self.settings.default_max_queue_size
            if max_queue_size is None
            else max_queue_size,
        )
        self.logger = logger if logger is not None else get_logger(__name__)

        self.task_queue: PriorityQueue = PriorityQueue(
            maxsize=self.max_queue_size
        )
        self.tasks: Dict[str, Task] = {}
        self.workers: List[threading.Thread] = []
        self.is_running = False

        self._state_lock = threading.RLock()
        self._pending_condition = threading.Condition(self._state_lock)
        self._stop_event = threading.Event()
        self._sequence = itertools.count()
        self._accepting = True
        self._closed = False
        self._pending_tasks = 0
        self._active_tasks = 0
        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0
        self._timed_out_tasks = 0
        self._worker_errors = 0

    @staticmethod
    def _positive_integer(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        normalized = int(value)
        if normalized <= 0:
            raise ValueError(f"{name} must be greater than zero")
        return normalized

    @staticmethod
    def _validate_timeout(timeout: Any) -> float | None:
        if timeout is None:
            return None
        if isinstance(timeout, bool) or not isinstance(timeout, Real):
            raise TypeError("timeout must be a real number or null")
        normalized = float(timeout)
        if not math.isfinite(normalized) or normalized <= 0:
            raise ValueError("timeout must be a positive finite number")
        return normalized

    def start(self) -> None:
        with self._state_lock:
            if self.is_running:
                return
            if self._closed:
                raise RuntimeError("Task queue is closed")
            self.is_running = True
            self._stop_event.clear()
            workers = [
                threading.Thread(
                    target=self._worker_loop,
                    name=f"TaskQueueWorker-{index}",
                    daemon=True,
                )
                for index in range(self.max_workers)
            ]
            self.workers = workers
        for worker in workers:
            worker.start()
        self.logger.info(
            "Task queue started with %d workers",
            self.max_workers,
        )

    def submit(
        self,
        func: Callable,
        *args,
        priority: TaskPriority = TaskPriority.NORMAL,
        max_retries: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> str:
        if not callable(func):
            raise TypeError("func must be callable")
        if not isinstance(priority, TaskPriority):
            raise TypeError("priority must be a TaskPriority")
        retries = self._positive_or_zero_integer("max_retries", max_retries)
        normalized_timeout = self._validate_timeout(timeout)
        task = Task(
            task_id=str(uuid.uuid4()),
            func=func,
            args=args,
            kwargs=dict(kwargs),
            priority=priority,
            max_retries=retries,
            timeout=normalized_timeout,
        )
        with self._state_lock:
            if not self._accepting or self._closed:
                raise RuntimeError("Task queue is not accepting new tasks")
            self.tasks[task.task_id] = task
            try:
                self.task_queue.put(
                    self._queue_entry(task),
                    timeout=self.settings.enqueue_timeout_seconds,
                )
            except Full as exc:
                self.tasks.pop(task.task_id, None)
                raise RuntimeError("Task queue is full") from exc
            self._pending_tasks += 1
            self._total_tasks += 1
            self._cleanup_old_tasks_locked()
            self._pending_condition.notify_all()
        self.logger.debug(
            "Task submitted: %s (priority=%s)",
            task.task_id,
            priority.name,
        )
        return task.task_id

    @staticmethod
    def _positive_or_zero_integer(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        normalized = int(value)
        if normalized < 0:
            raise ValueError(f"{name} must be non-negative")
        return normalized

    def _queue_entry(self, task: Task) -> tuple[int, int, str]:
        return (task.priority.value, next(self._sequence), task.task_id)

    def _worker_loop(self) -> None:
        while True:
            try:
                _priority, _sequence, task_id = self.task_queue.get(
                    timeout=self.settings.worker_poll_interval_seconds
                )
            except Empty:
                with self._state_lock:
                    if self._closed and not self.is_running:
                        return
                continue

            try:
                if task_id == self._SENTINEL_ID:
                    return
                with self._state_lock:
                    task = self.tasks.get(task_id)
                    if task is None or task.status == TaskStatus.CANCELLED:
                        continue
                    task.status = TaskStatus.RUNNING
                    task.started_at = time.time()
                    task.completed_at = None
                    self._active_tasks += 1
                    self._pending_condition.notify_all()
                try:
                    self._execute_task(task)
                finally:
                    with self._state_lock:
                        self._active_tasks -= 1
                        self._pending_condition.notify_all()
            except BaseException as exc:
                with self._state_lock:
                    self._record_worker_error_locked(task_id, exc)
                    self._pending_condition.notify_all()
                self.logger.error("Task queue worker error: %s", exc)
            finally:
                self.task_queue.task_done()

    def _execute_task(self, task: Task) -> None:
        try:
            result = self._run_callable(task)
        except BaseException as exc:
            error = exc if isinstance(exc, Exception) else RuntimeError(str(exc))
            timed_out = isinstance(error, TimeoutError)
            should_retry = False
            with self._state_lock:
                task.error = str(error)
                if timed_out:
                    self._timed_out_tasks += 1
                should_retry = (
                    not timed_out
                    and task.retry_count < task.max_retries
                    and not self._closed
                )
                if should_retry:
                    task.retry_count += 1
                    task.status = TaskStatus.PENDING
                    task.started_at = None
                    task.completed_at = None
                else:
                    task.status = TaskStatus.FAILED
                    task.completed_at = time.time()
                    self._failed_tasks += 1
                    self._finish_pending_locked(task)
                self._pending_condition.notify_all()
            if should_retry:
                self.logger.warning(
                    "Task failed; retrying %d/%d: %s",
                    task.retry_count,
                    task.max_retries,
                    task.task_id,
                )
                self._requeue_after_delay(task)
            else:
                self.logger.error(
                    "Task failed: %s, error=%s",
                    task.task_id,
                    error,
                )
            return

        with self._state_lock:
            task.result = result
            task.error = None
            task.status = TaskStatus.COMPLETED
            task.completed_at = time.time()
            self._completed_tasks += 1
            self._finish_pending_locked(task)
            self._pending_condition.notify_all()
        self.logger.debug("Task completed: %s", task.task_id)

    def _record_worker_error_locked(
        self,
        task_id: str,
        exc: BaseException,
    ) -> None:
        self._worker_errors += 1
        task = self.tasks.get(task_id)
        if task is None or task.status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }:
            return
        task.status = TaskStatus.FAILED
        task.error = f"Task queue worker error: {exc}"
        task.completed_at = time.time()
        self._failed_tasks += 1
        self._finish_pending_locked(task)

    def _run_callable(self, task: Task) -> Any:
        if task.timeout is None:
            return task.func(*task.args, **task.kwargs)

        completed = threading.Event()
        outcome: dict[str, Any] = {}

        def invoke() -> None:
            try:
                outcome["result"] = task.func(*task.args, **task.kwargs)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                completed.set()

        helper = threading.Thread(
            target=invoke,
            name=f"TaskTimeout-{task.task_id}",
            daemon=True,
        )
        helper.start()
        if not completed.wait(task.timeout):
            raise TimeoutError(f"Task timed out after {task.timeout} seconds")
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("result")

    def _requeue_after_delay(self, task: Task) -> None:
        if self.settings.retry_delay_seconds > 0:
            self._stop_event.wait(self.settings.retry_delay_seconds)
        with self._state_lock:
            if self._closed or task.status == TaskStatus.CANCELLED:
                if task.status != TaskStatus.CANCELLED:
                    task.status = TaskStatus.FAILED
                    task.error = "Task retry abandoned because queue closed"
                    task.completed_at = time.time()
                    self._failed_tasks += 1
                    self._finish_pending_locked(task)
                self._pending_condition.notify_all()
                return
            try:
                self.task_queue.put(
                    self._queue_entry(task),
                    timeout=self.settings.enqueue_timeout_seconds,
                )
            except Full:
                task.status = TaskStatus.FAILED
                task.error = "Task retry could not be queued"
                task.completed_at = time.time()
                self._failed_tasks += 1
                self._finish_pending_locked(task)
            self._pending_condition.notify_all()

    def cancel_task(self, task_id: str) -> bool:
        with self._state_lock:
            task = self.tasks.get(task_id)
            if task is None or task.status != TaskStatus.PENDING:
                return False
            task.status = TaskStatus.CANCELLED
            task.completed_at = time.time()
            self._cancelled_tasks += 1
            self._finish_pending_locked(task)
            self._pending_condition.notify_all()
            return True

    def get_task(self, task_id: str) -> Optional[Task]:
        with self._state_lock:
            return self.tasks.get(task_id)

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            task = self.tasks.get(task_id)
            if task is None:
                return None
            return {
                "task_id": task.task_id,
                "status": task.status.value,
                "priority": task.priority.name,
                "created_at": task.created_at,
                "started_at": task.started_at,
                "completed_at": task.completed_at,
                "retry_count": task.retry_count,
                "error": task.error,
            }

    def list_tasks(self, status: TaskStatus | None = None) -> List[Task]:
        if status is not None and not isinstance(status, TaskStatus):
            raise TypeError("status must be a TaskStatus or null")
        with self._state_lock:
            tasks = list(self.tasks.values())
            if status is None:
                return tasks
            return [task for task in tasks if task.status == status]

    def wait_for_task(
        self,
        task_id: str,
        timeout: float | None = None,
    ) -> bool:
        deadline = self._deadline(timeout)
        with self._pending_condition:
            while True:
                task = self.tasks.get(task_id)
                if task is None:
                    return False
                if task.status in {
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                }:
                    return True
                remaining = self._remaining(deadline)
                if remaining == 0:
                    return False
                self._pending_condition.wait(remaining)

    def wait_for_all(self, timeout: float | None = None) -> bool:
        deadline = self._deadline(timeout)
        with self._pending_condition:
            while self._pending_tasks > 0:
                remaining = self._remaining(deadline)
                if remaining == 0:
                    return False
                self._pending_condition.wait(remaining)
            return True

    @staticmethod
    def _deadline(timeout: float | None) -> float | None:
        normalized = TaskQueue._validate_wait_timeout(timeout)
        return None if normalized is None else time.monotonic() + normalized

    @staticmethod
    def _validate_wait_timeout(timeout: Any) -> float | None:
        if timeout is None:
            return None
        if isinstance(timeout, bool) or not isinstance(timeout, Real):
            raise TypeError("wait timeout must be a real number or null")
        normalized = float(timeout)
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError("wait timeout must be non-negative and finite")
        return normalized

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def stop(
        self,
        wait: bool = True,
        timeout: float | None = None,
    ) -> bool:
        if not isinstance(wait, bool):
            raise TypeError("wait must be boolean")
        shutdown_timeout = (
            self.settings.shutdown_timeout_seconds
            if timeout is None
            else self._validate_wait_timeout(timeout)
        )
        with self._state_lock:
            if self._closed:
                return not any(worker.is_alive() for worker in self.workers)
            self._accepting = False
            self._closed = True
            started = self.is_running

        drained = True
        if wait and started:
            drained = self.wait_for_all(shutdown_timeout)

        with self._state_lock:
            if not drained or not wait or not started:
                self._cancel_pending_locked()
            self.is_running = False
            self._stop_event.set()
            workers = list(self.workers)
            for _worker in workers:
                try:
                    self.task_queue.put_nowait(
                        (
                            max(priority.value for priority in TaskPriority) + 1,
                            next(self._sequence),
                            self._SENTINEL_ID,
                        )
                    )
                except Full:
                    break
            self._pending_condition.notify_all()

        deadline = (
            None
            if shutdown_timeout is None
            else time.monotonic() + shutdown_timeout
        )
        for worker in workers:
            if worker is threading.current_thread():
                drained = False
                continue
            remaining = self._remaining(deadline)
            worker.join(remaining)
        with self._state_lock:
            alive = [worker for worker in workers if worker.is_alive()]
            self.workers = alive
        clean_stop = drained and not alive
        self.logger.info("Task queue stopped (clean=%s)", clean_stop)
        return clean_stop

    close = stop

    def _cancel_pending_locked(self) -> None:
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING:
                task.status = TaskStatus.CANCELLED
                task.completed_at = time.time()
                self._cancelled_tasks += 1
                self._finish_pending_locked(task)

    def _finish_pending_locked(self, task: Task) -> None:
        if not task._pending_accounted:
            return
        task._pending_accounted = False
        self._pending_tasks -= 1

    def _cleanup_old_tasks(self) -> None:
        with self._state_lock:
            self._cleanup_old_tasks_locked()

    def _cleanup_old_tasks_locked(self) -> None:
        retention_limit = (
            self.max_queue_size
            * self.settings.history_retention_multiplier
        )
        if len(self.tasks) <= retention_limit:
            return
        finished = sorted(
            (
                task
                for task in self.tasks.values()
                if task.status
                in {
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                }
            ),
            key=lambda task: task.completed_at or task.created_at,
        )
        overflow = len(self.tasks) - retention_limit
        for task in finished[:overflow]:
            self.tasks.pop(task.task_id, None)

    def get_statistics(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "total_tasks": self._total_tasks,
                "completed_tasks": self._completed_tasks,
                "failed_tasks": self._failed_tasks,
                "cancelled_tasks": self._cancelled_tasks,
                "timed_out_tasks": self._timed_out_tasks,
                "worker_errors": self._worker_errors,
                "pending_tasks": self._pending_tasks,
                "running_tasks": self._active_tasks,
                "queue_size": self.task_queue.qsize(),
                "max_workers": self.max_workers,
                "is_running": self.is_running,
                "accepting_tasks": self._accepting,
                "closed": self._closed,
            }

    def reset_statistics(self) -> None:
        with self._state_lock:
            self._total_tasks = 0
            self._completed_tasks = 0
            self._failed_tasks = 0
            self._cancelled_tasks = 0
            self._timed_out_tasks = 0
            self._worker_errors = 0

    def __enter__(self) -> "TaskQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop(wait=True)
        return False


def create_task_queue(
    max_workers: int | None = None,
    max_queue_size: int | None = None,
    logger: Optional[logging.Logger] = None,
    *,
    config: Any = None,
) -> TaskQueue:
    return TaskQueue(
        max_workers=max_workers,
        max_queue_size=max_queue_size,
        logger=logger,
        config=config,
    )


__all__ = [
    "Task",
    "TaskPriority",
    "TaskQueue",
    "TaskStatus",
    "create_task_queue",
]
