from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import yaml

from yolov8.utils.common.task_queue import (
    Task,
    TaskPriority,
    TaskQueue,
    TaskStatus,
    create_task_queue,
)
from yolov8.utils.common.task_queue_config import (
    CONFIG_PREFIX,
    TaskQueueSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def config_values(**overrides) -> dict[str, object]:
    values = {
        "default_max_workers": 2,
        "default_max_queue_size": 8,
        "worker_poll_interval_seconds": 0.01,
        "shutdown_timeout_seconds": 0.5,
        "enqueue_timeout_seconds": 0.01,
        "retry_delay_seconds": 0.01,
        "history_retention_multiplier": 2,
    }
    values.update(overrides)
    return {
        f"{CONFIG_PREFIX}.{name}": value
        for name, value in values.items()
    }


class FakeLogger:
    def __init__(self, *, falsey: bool = False) -> None:
        self.falsey = falsey
        self.messages: list[tuple[str, str]] = []

    def __bool__(self) -> bool:
        return not self.falsey

    def _record(self, level, message, *args) -> None:
        rendered = str(message) % args if args else str(message)
        self.messages.append((level, rendered))

    def debug(self, message, *args) -> None:
        self._record("debug", message, *args)

    def info(self, message, *args) -> None:
        self._record("info", message, *args)

    def warning(self, message, *args) -> None:
        self._record("warning", message, *args)

    def error(self, message, *args) -> None:
        self._record("error", message, *args)


def make_queue(
    *,
    max_workers=1,
    max_queue_size=8,
    logger=None,
    **config_overrides,
) -> TaskQueue:
    return TaskQueue(
        max_workers=max_workers,
        max_queue_size=max_queue_size,
        logger=logger if logger is not None else FakeLogger(),
        config=config_values(**config_overrides),
    )


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_task_queue_configuration_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["task_queue"])
    assert sections == [sections[0]] * len(sections)
    assert TaskQueueSettings.from_config().default_max_workers == 4


def test_settings_parse_nested_and_keyword_only_sources() -> None:
    nested = {
        "task_queue": {
            key.removeprefix(f"{CONFIG_PREFIX}."): value
            for key, value in config_values().items()
        }
    }

    class KeywordOnlyConfig:
        @staticmethod
        def get(key, *, default):
            return config_values().get(key, default)

    nested_settings = TaskQueueSettings.from_config(nested)
    keyword_settings = TaskQueueSettings.from_config(KeywordOnlyConfig())
    assert nested_settings.default_max_queue_size == 8
    assert keyword_settings.retry_delay_seconds == 0.01


@pytest.mark.parametrize(
    ("config", "error_type"),
    [
        ({}, ValueError),
        (object(), TypeError),
        (config_values(default_max_workers=True), ValueError),
        (config_values(default_max_workers=0), ValueError),
        (config_values(default_max_workers=1.5), ValueError),
        (config_values(default_max_workers="bad"), ValueError),
        (config_values(default_max_workers=float("inf")), ValueError),
        (config_values(worker_poll_interval_seconds=True), ValueError),
        (config_values(worker_poll_interval_seconds=-1), ValueError),
        (config_values(worker_poll_interval_seconds="bad"), ValueError),
        (
            config_values(worker_poll_interval_seconds=float("nan")),
            ValueError,
        ),
    ],
)
def test_settings_reject_invalid_values(config, error_type) -> None:
    with pytest.raises(error_type):
        TaskQueueSettings.from_config(config)


def test_constructor_uses_defaults_preserves_falsey_logger_and_validates() -> None:
    logger = FakeLogger(falsey=True)
    queue = TaskQueue(logger=logger, config=config_values())
    assert queue.logger is logger
    assert queue.max_workers == 2
    assert queue.max_queue_size == 8
    for kwargs, error_type in (
        ({"max_workers": True}, TypeError),
        ({"max_workers": 0}, ValueError),
        ({"max_queue_size": "8"}, TypeError),
        ({"max_queue_size": -1}, ValueError),
    ):
        with pytest.raises(error_type):
            TaskQueue(config=config_values(), **kwargs)


def test_submit_validates_inputs_and_full_queue_is_bounded() -> None:
    queue = make_queue(
        max_queue_size=1,
        enqueue_timeout_seconds=0,
    )
    for operation, error_type in (
        (lambda: queue.submit(None), TypeError),
        (lambda: queue.submit(lambda: None, priority=1), TypeError),
        (lambda: queue.submit(lambda: None, max_retries=True), TypeError),
        (lambda: queue.submit(lambda: None, max_retries=-1), ValueError),
        (lambda: queue.submit(lambda: None, timeout=True), TypeError),
        (lambda: queue.submit(lambda: None, timeout=0), ValueError),
        (
            lambda: queue.submit(lambda: None, timeout=float("inf")),
            ValueError,
        ),
    ):
        with pytest.raises(error_type):
            operation()

    first = queue.submit(lambda: None)
    with pytest.raises(RuntimeError, match="full"):
        queue.submit(lambda: None)
    assert list(queue.tasks) == [first]
    assert queue.stop(wait=False)


def test_priority_order_arguments_status_and_terminal_lifecycle() -> None:
    order = []
    queue = make_queue()
    low = queue.submit(
        lambda value, *, suffix: order.append(value + suffix),
        "low",
        suffix="-done",
        priority=TaskPriority.LOW,
    )
    high = queue.submit(
        lambda: order.append("high"),
        priority=TaskPriority.HIGH,
    )
    critical = queue.submit(
        lambda: order.append("critical"),
        priority=TaskPriority.CRITICAL,
    )

    queue.start()
    queue.start()
    assert queue.wait_for_all(1.0)
    assert order == ["critical", "high", "low-done"]
    assert queue.get_task_status(low)["status"] == "completed"
    assert queue.get_task_status("missing") is None
    assert queue.get_task(high).result is None
    assert len(queue.list_tasks(TaskStatus.COMPLETED)) == 3
    assert queue.get_statistics()["completed_tasks"] == 3
    assert queue.stop()
    assert queue.stop()
    with pytest.raises(RuntimeError, match="closed"):
        queue.start()
    with pytest.raises(RuntimeError, match="accepting"):
        queue.submit(lambda: None)
    assert queue.get_task(critical).completed_at is not None


def test_retry_succeeds_and_clears_previous_error() -> None:
    attempts = 0

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("first failure")
        return "ok"

    queue = make_queue(retry_delay_seconds=0)
    task_id = queue.submit(flaky, max_retries=1)
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    task = queue.get_task(task_id)
    assert attempts == 2
    assert task.status == TaskStatus.COMPLETED
    assert task.retry_count == 1
    assert task.result == "ok"
    assert task.error is None
    assert queue.stop()


def test_retry_exhaustion_records_one_terminal_failure() -> None:
    attempts = 0

    def failing() -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("always")

    queue = make_queue(retry_delay_seconds=0)
    task_id = queue.submit(failing, max_retries=1)
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    task = queue.get_task(task_id)
    assert attempts == 2
    assert task.status == TaskStatus.FAILED
    assert task.retry_count == 1
    assert task.error == "always"
    assert queue.get_statistics()["failed_tasks"] == 1
    assert queue.stop()


def test_timeout_returns_promptly_and_is_never_retried() -> None:
    release = threading.Event()
    started = threading.Event()
    attempts = 0

    def blocking() -> None:
        nonlocal attempts
        attempts += 1
        started.set()
        release.wait(1.0)

    queue = make_queue()
    task_id = queue.submit(blocking, timeout=0.02, max_retries=3)
    queue.start()
    assert started.wait(0.5)
    assert queue.wait_for_task(task_id, 0.5)
    task = queue.get_task(task_id)
    assert task.status == TaskStatus.FAILED
    assert "timed out" in task.error
    assert task.retry_count == 0
    assert attempts == 1
    assert queue.get_statistics()["timed_out_tasks"] == 1
    release.set()
    assert queue.stop()


def test_timed_callable_propagates_user_exception() -> None:
    queue = make_queue()
    task_id = queue.submit(
        lambda: (_ for _ in ()).throw(RuntimeError("helper failed")),
        timeout=0.5,
    )
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    assert queue.get_task(task_id).error == "helper failed"
    assert queue.stop()


def test_timed_callable_can_complete_successfully() -> None:
    queue = make_queue()
    task_id = queue.submit(lambda: 11, timeout=0.5)
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    assert queue.get_task(task_id).result == 11
    assert queue.stop()


def test_base_exception_is_converted_to_terminal_task_failure() -> None:
    queue = make_queue()
    task_id = queue.submit(
        lambda: (_ for _ in ()).throw(SystemExit("task exit"))
    )
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    task = queue.get_task(task_id)
    assert task.status == TaskStatus.FAILED
    assert task.error == "task exit"
    assert queue.stop()


def test_cancelled_pending_task_never_executes() -> None:
    executed = []
    queue = make_queue()
    task_id = queue.submit(lambda: executed.append(True))
    assert queue.cancel_task(task_id)
    assert not queue.cancel_task(task_id)
    assert not queue.cancel_task("missing")
    queue.start()
    assert queue.wait_for_all(0.5)
    assert executed == []
    assert queue.get_task(task_id).status == TaskStatus.CANCELLED
    assert queue.get_statistics()["cancelled_tasks"] == 1
    assert queue.stop()


def test_running_and_completed_tasks_cannot_be_cancelled() -> None:
    started = threading.Event()
    release = threading.Event()
    queue = make_queue()

    def blocking() -> str:
        started.set()
        release.wait(1.0)
        return "done"

    task_id = queue.submit(blocking)
    queue.start()
    assert started.wait(0.5)
    assert not queue.cancel_task(task_id)
    release.set()
    assert queue.wait_for_task(task_id, 1.0)
    assert not queue.cancel_task(task_id)
    assert queue.stop()


def test_stop_wait_true_drains_and_closes_queue() -> None:
    completed = []
    queue = make_queue(max_workers=2)
    queue.start()
    for index in range(4):
        queue.submit(lambda value=index: completed.append(value))
    assert queue.stop(wait=True, timeout=1.0)
    assert sorted(completed) == [0, 1, 2, 3]
    stats = queue.get_statistics()
    assert stats["pending_tasks"] == 0
    assert stats["closed"] is True
    assert stats["accepting_tasks"] is False


def test_stop_without_wait_cancels_queued_work_and_reports_live_worker() -> None:
    started = threading.Event()
    release = threading.Event()
    executed = []
    queue = make_queue(max_queue_size=4)

    def blocking() -> None:
        started.set()
        release.wait(1.0)
        executed.append("active")

    active_id = queue.submit(blocking)
    queued_id = queue.submit(lambda: executed.append("queued"))
    queue.start()
    assert started.wait(0.5)
    assert not queue.stop(wait=False, timeout=0.01)
    assert queue.get_task(queued_id).status == TaskStatus.CANCELLED
    assert queue.get_task(active_id).status == TaskStatus.RUNNING
    release.set()
    assert wait_until(lambda: not queue.workers, timeout=1.0) is False
    assert wait_until(
        lambda: not any(worker.is_alive() for worker in queue.workers),
        timeout=1.0,
    )
    assert queue.stop()
    assert executed == ["active"]


def test_wait_and_list_validation_and_unknown_tasks() -> None:
    queue = make_queue()
    task_id = queue.submit(lambda: None)
    completed = Task(
        task_id="completed",
        func=lambda: None,
        status=TaskStatus.COMPLETED,
        _pending_accounted=False,
    )
    queue.tasks[completed.task_id] = completed
    assert not queue.wait_for_all(0)
    assert not queue.wait_for_task(task_id, 0)
    assert not queue.wait_for_task("missing", 0.1)
    assert queue.list_tasks() == [queue.get_task(task_id), completed]
    assert queue.list_tasks(TaskStatus.PENDING) == [queue.get_task(task_id)]
    for timeout, error_type in (
        (True, TypeError),
        (-1, ValueError),
        (float("nan"), ValueError),
    ):
        with pytest.raises(error_type):
            queue.wait_for_all(timeout)
    with pytest.raises(TypeError, match="TaskStatus"):
        queue.list_tasks("pending")
    assert queue.cancel_task(task_id)
    assert queue.wait_for_task(task_id, 0)
    assert queue.stop(wait=False)


def test_unbounded_wait_uses_condition_until_task_finishes() -> None:
    release = threading.Event()
    queue = make_queue()
    task_id = queue.submit(lambda: release.wait(0.5))
    queue.start()
    timer = threading.Timer(0.02, release.set)
    timer.start()
    try:
        assert queue.wait_for_task(task_id)
        assert queue.wait_for_all()
    finally:
        timer.cancel()
    assert queue.stop()


def test_stop_validates_wait_flag() -> None:
    queue = make_queue()
    with pytest.raises(TypeError, match="boolean"):
        queue.stop(wait=1)
    assert queue.stop(wait=False)


def test_context_factory_and_statistics_reset() -> None:
    with create_task_queue(
        max_workers=1,
        max_queue_size=2,
        logger=FakeLogger(),
        config=config_values(),
    ) as queue:
        task_id = queue.submit(lambda: 7)
        assert queue.wait_for_task(task_id, 1.0)
        assert queue.get_task(task_id).result == 7
        queue.reset_statistics()
        stats = queue.get_statistics()
        assert stats["total_tasks"] == 0
        assert stats["completed_tasks"] == 0
    assert queue.get_statistics()["closed"] is True


def test_history_cleanup_retains_newest_terminal_records() -> None:
    queue = make_queue(
        max_queue_size=2,
        history_retention_multiplier=1,
    )
    for index in range(5):
        task = Task(
            task_id=str(index),
            func=lambda: None,
            status=TaskStatus.COMPLETED,
            created_at=float(index),
            completed_at=float(index),
            _pending_accounted=False,
        )
        queue.tasks[task.task_id] = task
    queue._cleanup_old_tasks()
    assert list(queue.tasks) == ["3", "4"]
    queue.stop(wait=False)


def test_retry_queue_full_and_closed_paths_finalize_pending_task(
    monkeypatch,
) -> None:
    queue = make_queue(
        max_queue_size=1,
        enqueue_timeout_seconds=0,
        retry_delay_seconds=0,
    )
    task = Task(task_id="retry", func=lambda: None)
    queue.tasks[task.task_id] = task
    queue._pending_tasks = 1
    queue.task_queue.put_nowait((0, 0, "occupied"))
    queue._requeue_after_delay(task)
    assert task.status == TaskStatus.FAILED
    assert task.error == "Task retry could not be queued"
    assert queue._pending_tasks == 0
    queue.task_queue.get_nowait()
    queue.task_queue.task_done()

    closed_task = Task(task_id="closed", func=lambda: None)
    queue.tasks[closed_task.task_id] = closed_task
    queue._pending_tasks = 1
    queue._closed = True
    queue._requeue_after_delay(closed_task)
    assert closed_task.status == TaskStatus.FAILED
    assert "queue closed" in closed_task.error
    assert queue._pending_tasks == 0

    cancelled = Task(
        task_id="cancelled",
        func=lambda: None,
        status=TaskStatus.CANCELLED,
        _pending_accounted=False,
    )
    queue._requeue_after_delay(cancelled)
    assert cancelled.status == TaskStatus.CANCELLED


def test_retry_uses_configured_nonzero_delay(monkeypatch) -> None:
    queue = make_queue(retry_delay_seconds=0.25)
    waits = []
    monkeypatch.setattr(
        queue._stop_event,
        "wait",
        lambda seconds: waits.append(seconds) or False,
    )
    task = Task(task_id="delayed", func=lambda: None)
    queue.tasks[task.task_id] = task
    queue._pending_tasks = 1
    queue._requeue_after_delay(task)
    assert waits == [0.25]
    assert queue.task_queue.get_nowait()[2] == task.task_id
    queue.task_queue.task_done()
    queue.cancel_task(task.task_id)
    queue.stop(wait=False)


def test_worker_internal_error_fails_task_and_releases_waiter(
    monkeypatch,
) -> None:
    queue = make_queue()
    monkeypatch.setattr(
        queue,
        "_execute_task",
        lambda _task: (_ for _ in ()).throw(RuntimeError("internal")),
    )
    task_id = queue.submit(lambda: None)
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    task = queue.get_task(task_id)
    assert task.status == TaskStatus.FAILED
    assert "worker error" in task.error
    stats = queue.get_statistics()
    assert stats["worker_errors"] == 1
    assert stats["failed_tasks"] == 1
    assert queue.stop()


def test_worker_error_guard_ignores_missing_and_terminal_tasks() -> None:
    queue = make_queue()
    completed = Task(
        task_id="done",
        func=lambda: None,
        status=TaskStatus.COMPLETED,
        _pending_accounted=False,
    )
    queue.tasks[completed.task_id] = completed
    with queue._state_lock:
        queue._record_worker_error_locked("missing", RuntimeError("missing"))
        queue._record_worker_error_locked("done", RuntimeError("done"))
    assert completed.status == TaskStatus.COMPLETED
    assert queue.get_statistics()["worker_errors"] == 2
    queue.stop(wait=False)


def test_worker_balances_unknown_queue_entry_and_closed_poll() -> None:
    active_idle = make_queue(worker_poll_interval_seconds=0.01)
    active_idle.start()
    assert wait_until(lambda: active_idle.workers[0].is_alive())
    time.sleep(0.03)
    assert active_idle.stop()

    idle = make_queue(worker_poll_interval_seconds=0)
    idle._closed = True
    idle.is_running = False
    idle._worker_loop()


def test_worker_directly_balances_sentinel_missing_and_cancelled_entries() -> None:
    sentinel = make_queue(worker_poll_interval_seconds=0)
    sentinel.task_queue.put_nowait((0, 0, sentinel._SENTINEL_ID))
    sentinel._worker_loop()
    assert sentinel.task_queue.unfinished_tasks == 0

    missing = make_queue(worker_poll_interval_seconds=0)
    missing._closed = True
    missing.task_queue.put_nowait((0, 0, "missing"))
    missing._worker_loop()
    assert missing.task_queue.unfinished_tasks == 0

    cancelled = make_queue(worker_poll_interval_seconds=0)
    task = Task(
        task_id="cancelled",
        func=lambda: None,
        status=TaskStatus.CANCELLED,
        _pending_accounted=False,
    )
    cancelled.tasks[task.task_id] = task
    cancelled._closed = True
    cancelled.task_queue.put_nowait((0, 0, task.task_id))
    cancelled._worker_loop()
    assert cancelled.task_queue.unfinished_tasks == 0


def test_stop_handles_full_queue_when_sentinel_cannot_be_inserted() -> None:
    class FakeWorker:
        @staticmethod
        def is_alive() -> bool:
            return False

        @staticmethod
        def join(_timeout) -> None:
            return None

    queue = make_queue(
        max_queue_size=1,
        enqueue_timeout_seconds=0,
    )
    queue.submit(lambda: None)
    queue.workers = [FakeWorker()]
    assert queue.stop(wait=False)


def test_finish_pending_is_idempotent() -> None:
    queue = make_queue()
    task = Task(task_id="once", func=lambda: None)
    queue._pending_tasks = 1
    with queue._state_lock:
        queue._finish_pending_locked(task)
        queue._finish_pending_locked(task)
    assert queue._pending_tasks == 0
    queue.stop(wait=False)


def test_repeated_stop_reports_still_alive_worker() -> None:
    class AliveWorker:
        @staticmethod
        def is_alive() -> bool:
            return True

    queue = make_queue()
    queue._closed = True
    queue.workers = [AliveWorker()]
    assert not queue.stop()


def test_task_can_close_queue_from_its_worker() -> None:
    queue = make_queue()
    results = []

    def close_from_worker() -> None:
        results.append(queue.stop(wait=False, timeout=0))

    task_id = queue.submit(close_from_worker)
    queue.start()
    assert queue.wait_for_task(task_id, 1.0)
    assert results == [False]
    assert wait_until(
        lambda: not any(worker.is_alive() for worker in queue.workers),
        timeout=1.0,
    )
    assert queue.stop()
