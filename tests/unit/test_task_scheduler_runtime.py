from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from yolov8.utils.common.task_scheduler import (
    Task,
    TaskScheduler,
    TaskStatus,
    create_task_scheduler,
)
from yolov8.utils.common.task_scheduler_config import TaskSchedulerSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_SETTINGS = {
    "default_max_workers": 1,
    "default_max_queue_size": 16,
    "scheduler_poll_interval_seconds": 0.005,
    "worker_poll_interval_seconds": 0.005,
    "shutdown_timeout_seconds": 1.0,
    "default_retry_delay_seconds": 0.005,
    "history_retention_multiplier": 2,
}


class FalseyLogger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, tuple]] = []

    def __bool__(self) -> bool:
        return False

    def _record(self, level: str, *args, **_kwargs) -> None:
        self.messages.append((level, args))

    def info(self, *args, **kwargs) -> None:
        self._record("info", *args, **kwargs)

    def warning(self, *args, **kwargs) -> None:
        self._record("warning", *args, **kwargs)

    def error(self, *args, **kwargs) -> None:
        self._record("error", *args, **kwargs)


def make_scheduler(**overrides) -> TaskScheduler:
    scheduler_keys = {
        "max_workers",
        "max_queue_size",
        "logger",
        "settings",
    }
    scheduler_options = {
        key: overrides.pop(key)
        for key in tuple(overrides)
        if key in scheduler_keys
    }
    config = {"task_scheduler": {**BASE_SETTINGS, **overrides}}
    return TaskScheduler(config=config, **scheduler_options)


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return bool(predicate())


def test_task_scheduler_configuration_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_PATHS:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["task_scheduler"])
    assert all(section == sections[0] for section in sections)
    assert TaskSchedulerSettings.from_config(
        {"task_scheduler": sections[0]}
    ) == TaskSchedulerSettings(
        default_max_workers=4,
        default_max_queue_size=1000,
        scheduler_poll_interval_seconds=0.1,
        worker_poll_interval_seconds=0.1,
        shutdown_timeout_seconds=5.0,
        default_retry_delay_seconds=1.0,
        history_retention_multiplier=2,
    )


def test_settings_support_flat_nested_and_keyword_only_sources() -> None:
    expected = TaskSchedulerSettings.from_config(
        {"task_scheduler": BASE_SETTINGS}
    )
    flat = {
        f"task_scheduler.{key}": value
        for key, value in BASE_SETTINGS.items()
    }
    assert TaskSchedulerSettings.from_config(flat) == expected

    class PositionalGetter:
        def get(self, key, default):
            return flat.get(key, default)

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert TaskSchedulerSettings.from_config(PositionalGetter()) == expected
    assert TaskSchedulerSettings.from_config(KeywordOnlyGetter()) == expected


def test_settings_use_global_manager_when_source_is_omitted(monkeypatch) -> None:
    import yolov8.utils.config as config_module

    monkeypatch.setattr(
        config_module,
        "get_config_manager",
        lambda: {"task_scheduler": BASE_SETTINGS},
    )
    assert TaskSchedulerSettings.from_config() == TaskSchedulerSettings.from_config(
        {"task_scheduler": BASE_SETTINGS}
    )


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("default_max_workers", 0),
        ("default_max_workers", True),
        ("default_max_workers", object()),
        ("default_max_queue_size", 1.5),
        ("scheduler_poll_interval_seconds", -1),
        ("scheduler_poll_interval_seconds", True),
        ("worker_poll_interval_seconds", float("nan")),
        ("shutdown_timeout_seconds", float("inf")),
        ("default_retry_delay_seconds", object()),
        ("history_retention_multiplier", 0),
    ),
)
def test_settings_reject_invalid_values(key, value) -> None:
    config = {"task_scheduler": {**BASE_SETTINGS, key: value}}
    with pytest.raises(ValueError):
        TaskSchedulerSettings.from_config(config)


def test_settings_reject_missing_and_non_config_sources() -> None:
    config = {"task_scheduler": dict(BASE_SETTINGS)}
    del config["task_scheduler"]["default_max_workers"]
    with pytest.raises(ValueError, match="Missing task scheduler config"):
        TaskSchedulerSettings.from_config(config)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        TaskSchedulerSettings.from_config(object())


def test_constructor_uses_defaults_and_preserves_falsey_logger() -> None:
    logger = FalseyLogger()
    scheduler = make_scheduler(logger=logger)
    assert scheduler.logger is logger
    assert scheduler.max_workers == 1
    assert scheduler.max_queue_size == 16
    with pytest.raises(TypeError, match="TaskSchedulerSettings"):
        make_scheduler(settings=object())
    for options in (
        {"max_workers": 0},
        {"max_workers": True},
        {"max_queue_size": 0},
        {"max_queue_size": True},
    ):
        with pytest.raises(ValueError):
            make_scheduler(**options)


@pytest.mark.parametrize(
    ("changes", "error_type"),
    (
        ({"name": ""}, ValueError),
        ({"name": 3}, ValueError),
        ({"func": None}, TypeError),
        ({"args": "bad"}, TypeError),
        ({"kwargs": []}, TypeError),
        ({"delay": True}, ValueError),
        ({"delay": -1}, ValueError),
        ({"delay": math.inf}, ValueError),
        ({"schedule_time": "later"}, TypeError),
        ({"interval": 0}, ValueError),
        ({"max_retries": -1}, ValueError),
        ({"max_retries": True}, ValueError),
        ({"retry_delay": -1}, ValueError),
        ({"retry_delay": object()}, ValueError),
        ({"priority": True}, ValueError),
        ({"priority": 1.5}, ValueError),
        ({"dependencies": "task"}, TypeError),
        ({"dependencies": [""]}, ValueError),
    ),
)
def test_submit_validates_arguments(changes, error_type) -> None:
    scheduler = make_scheduler()
    options = {"name": "task", "func": lambda: None, **changes}
    with pytest.raises(error_type):
        scheduler.submit(**options)


def test_submit_rejects_conflicting_time_and_unknown_dependencies() -> None:
    scheduler = make_scheduler()
    nullable_args_id = scheduler.submit("nullable-args", lambda: None, args=None)
    assert scheduler.get_task(nullable_args_id).args == ()
    with pytest.raises(ValueError, match="mutually exclusive"):
        scheduler.submit(
            "task",
            lambda: None,
            delay=0,
            schedule_time=datetime.now(),
        )
    with pytest.raises(ValueError, match="existing tasks"):
        scheduler.submit(
            "task",
            lambda: None,
            dependencies=["missing"],
        )
    assert scheduler.stop()
    with pytest.raises(RuntimeError, match="closed"):
        scheduler.submit("closed", lambda: None)


def test_basic_execution_arguments_lifecycle_and_statistics() -> None:
    scheduler = make_scheduler()
    task_id = scheduler.submit(
        "sum",
        lambda first, second=0: first + second,
        args=[2],
        kwargs={"second": 3},
    )
    assert scheduler.get_task(task_id).status is TaskStatus.PENDING
    assert scheduler.set_task_priority(task_id, 7)
    assert scheduler.list_tasks() == [scheduler.get_task(task_id)]
    assert scheduler.list_tasks(TaskStatus.PENDING) == [
        scheduler.get_task(task_id)
    ]

    scheduler.start()
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    task = scheduler.get_task(task_id)
    assert task.status is TaskStatus.COMPLETED
    assert task.result == 5
    assert task.started_at is not None
    assert task.completed_at is not None
    assert scheduler.list_tasks(TaskStatus.PENDING) == []
    assert not scheduler.set_task_priority("missing", 1)
    statistics = scheduler.get_statistics()
    assert statistics["total_tasks"] == 1
    assert statistics["completed_tasks"] == 1
    assert statistics["successful_runs"] == 1
    assert statistics["stored_tasks"] == 1
    assert statistics["pending_tasks"] == 0
    assert scheduler.stop()
    with pytest.raises(RuntimeError, match="cannot be restarted"):
        scheduler.start()


def test_priority_and_submission_order_are_deterministic() -> None:
    scheduler = make_scheduler()
    executed: list[str] = []
    scheduler.submit("normal-first", executed.append, args=("normal-first",))
    scheduler.submit(
        "high-first",
        executed.append,
        args=("high-first",),
        priority=10,
    )
    scheduler.submit("normal-second", executed.append, args=("normal-second",))
    scheduler.start()
    assert scheduler.wait_for_all(1.0)
    assert executed == ["high-first", "normal-first", "normal-second"]
    assert scheduler.stop()


def test_delayed_and_timezone_aware_tasks_do_not_run_early() -> None:
    scheduler = make_scheduler()
    started = time.monotonic()
    observed: list[float] = []
    delayed_id = scheduler.submit(
        "delayed",
        lambda: observed.append(time.monotonic() - started),
        delay=0.04,
    )
    aware_id = scheduler.submit(
        "aware",
        lambda: "aware",
        schedule_time=datetime.now(timezone.utc) + timedelta(seconds=0.02),
    )
    scheduler.start()
    assert not scheduler.wait_for_task(delayed_id, 0.01)
    assert scheduler.wait_for_task(aware_id, 1.0)
    assert scheduler.wait_for_task(delayed_id, 1.0)
    assert observed[0] >= 0.025
    assert scheduler.stop()


def test_retry_succeeds_and_clears_previous_error() -> None:
    scheduler = make_scheduler()
    attempts = 0

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary")
        return "ok"

    task_id = scheduler.submit(
        "flaky",
        flaky,
        max_retries=1,
        retry_delay=0.01,
    )
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    task = scheduler.get_task(task_id)
    assert attempts == 2
    assert task.status is TaskStatus.COMPLETED
    assert task.result == "ok"
    assert task.error is None
    assert task.retry_count == 0
    statistics = scheduler.get_statistics()
    assert statistics["failed_attempts"] == 1
    assert statistics["retry_attempts"] == 1
    assert scheduler.stop()


def test_retry_exhaustion_converts_base_exception_to_failure() -> None:
    scheduler = make_scheduler()
    attempts = 0

    def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise KeyboardInterrupt()

    task_id = scheduler.submit("fail", fail, max_retries=1, retry_delay=0)
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    task = scheduler.get_task(task_id)
    assert attempts == 2
    assert task.status is TaskStatus.FAILED
    assert task.error == "KeyboardInterrupt"
    assert task.retry_count == 2
    assert scheduler.get_statistics()["failed_attempts"] == 2
    assert scheduler.stop()


def test_periodic_task_repeats_and_can_be_cancelled() -> None:
    scheduler = make_scheduler()
    runs: list[float] = []
    reached = threading.Event()

    def periodic() -> int:
        runs.append(time.monotonic())
        if len(runs) >= 3:
            reached.set()
        return len(runs)

    task_id = scheduler.submit("periodic", periodic, interval=0.03)
    scheduler.start()
    assert reached.wait(1.0)
    assert wait_until(lambda: scheduler.cancel(task_id), timeout=0.5)
    assert scheduler.wait_for_task(task_id, 1.0)
    count_after_cancel = len(runs)
    time.sleep(0.06)
    assert len(runs) == count_after_cancel
    assert scheduler.get_task(task_id).status is TaskStatus.CANCELLED
    assert scheduler.stop()


def test_dependencies_execute_in_order_without_duplicate_enqueue() -> None:
    scheduler = make_scheduler(max_workers=2)
    executed: list[str] = []
    dependency_id = scheduler.submit(
        "dependency",
        executed.append,
        args=("dependency",),
        priority=-10,
    )
    dependent_id = scheduler.submit(
        "dependent",
        executed.append,
        args=("dependent",),
        priority=100,
        dependencies=[dependency_id, dependency_id],
    )
    assert scheduler.task_dependencies[dependent_id] == [dependency_id]
    scheduler.start()
    assert scheduler.wait_for_all(1.0)
    assert executed == ["dependency", "dependent"]
    assert scheduler.stop()


@pytest.mark.parametrize("terminal_status", [TaskStatus.FAILED, TaskStatus.CANCELLED])
def test_failed_or_cancelled_dependency_fails_dependent(terminal_status) -> None:
    scheduler = make_scheduler()
    ran: list[str] = []
    if terminal_status is TaskStatus.FAILED:
        dependency_id = scheduler.submit(
            "dependency",
            lambda: (_ for _ in ()).throw(RuntimeError("broken")),
        )
    else:
        dependency_id = scheduler.submit("dependency", lambda: None)
    dependent_id = scheduler.submit(
        "dependent",
        lambda: ran.append("dependent"),
        dependencies=[dependency_id],
    )
    if terminal_status is TaskStatus.CANCELLED:
        assert scheduler.cancel(dependency_id)
    scheduler.start()
    assert scheduler.wait_for_task(dependent_id, 1.0)
    dependent = scheduler.get_task(dependent_id)
    assert dependent.status is TaskStatus.FAILED
    assert terminal_status.value in dependent.error
    assert ran == []
    assert scheduler.stop()


def test_dependency_validation_rejects_missing_self_cycle_and_periodic() -> None:
    scheduler = make_scheduler()
    first_id = scheduler.submit("first", lambda: None)
    second_id = scheduler.submit("second", lambda: None)
    periodic_id = scheduler.submit("periodic", lambda: None, interval=1)
    assert not scheduler.set_task_dependencies("missing", [])
    assert not scheduler.set_task_dependencies(first_id, ["missing"])
    assert not scheduler.set_task_dependencies(first_id, [first_id])
    assert not scheduler.set_task_dependencies(first_id, [periodic_id])
    assert scheduler.set_task_dependencies(first_id, [second_id])
    assert not scheduler.set_task_dependencies(second_id, [first_id])
    assert scheduler.task_dependencies[second_id] == []
    assert scheduler.stop()


def test_dependency_cycle_walk_handles_shared_completed_paths() -> None:
    scheduler = make_scheduler()
    root_id = scheduler.submit("root", lambda: None)
    left_id = scheduler.submit("left", lambda: None)
    right_id = scheduler.submit("right", lambda: None)
    target_id = scheduler.submit("target", lambda: None)
    assert scheduler.set_task_dependencies(left_id, [root_id])
    assert scheduler.set_task_dependencies(right_id, [root_id])
    assert scheduler.set_task_dependencies(target_id, [left_id, right_id])
    assert scheduler.stop()


def test_dependencies_and_priority_cannot_change_after_queue_or_run() -> None:
    scheduler = make_scheduler()
    release = threading.Event()
    task_id = scheduler.submit("running", lambda: release.wait(0.5))
    scheduler.start()
    assert wait_until(
        lambda: scheduler.get_task(task_id).status is TaskStatus.RUNNING
    )
    assert not scheduler.set_task_dependencies(task_id, [])
    assert not scheduler.set_task_priority(task_id, 2)
    release.set()
    assert scheduler.wait_for_task(task_id, 1.0)
    assert scheduler.stop()


def test_cancelled_pending_task_never_runs_and_running_cancel_is_rejected() -> None:
    scheduler = make_scheduler()
    ran: list[str] = []
    cancelled_id = scheduler.submit("cancelled", ran.append, args=("bad",))
    assert scheduler.cancel(cancelled_id)
    assert not scheduler.cancel(cancelled_id)
    assert not scheduler.cancel("missing")

    release = threading.Event()
    running_id = scheduler.submit("running", lambda: release.wait(0.5))
    scheduler.start()
    assert wait_until(
        lambda: scheduler.get_task(running_id).status is TaskStatus.RUNNING
    )
    assert not scheduler.cancel(running_id)
    release.set()
    assert scheduler.wait_for_all(1.0)
    assert not scheduler.cancel(running_id)
    assert ran == []
    assert scheduler.stop()


def test_wait_and_list_validation_and_unknown_tasks() -> None:
    scheduler = make_scheduler()
    task_id = scheduler.submit("pending", lambda: None, delay=1)
    assert not scheduler.wait_for_task("missing", 0)
    assert not scheduler.wait_for_task(task_id, 0)
    assert not scheduler.wait_for_all(0)
    with pytest.raises(TypeError, match="TaskStatus"):
        scheduler.list_tasks("pending")
    for timeout in (True, -1, float("nan")):
        with pytest.raises(ValueError):
            scheduler.wait_for_task(task_id, timeout)
    assert scheduler.cancel(task_id)
    assert scheduler.wait_for_all()
    assert scheduler.stop()


def test_unbounded_wait_uses_condition_until_execution_finishes() -> None:
    scheduler = make_scheduler()
    release = threading.Event()
    task_id = scheduler.submit("task", lambda: release.wait(0.5))
    scheduler.start()
    timer = threading.Timer(0.02, release.set)
    timer.start()
    try:
        assert scheduler.wait_for_task(task_id)
        assert scheduler.wait_for_all()
    finally:
        timer.cancel()
    assert scheduler.stop()


def test_stop_wait_drains_queued_work_and_cancels_future_work() -> None:
    scheduler = make_scheduler()
    release = threading.Event()
    started = threading.Event()
    executed: list[str] = []

    def first() -> None:
        started.set()
        release.wait(0.5)
        executed.append("first")

    first_id = scheduler.submit("first", first)
    second_id = scheduler.submit(
        "second",
        executed.append,
        args=("second",),
    )
    delayed_id = scheduler.submit("delayed", lambda: None, delay=5)
    scheduler.start()
    assert started.wait(1.0)
    timer = threading.Timer(0.02, release.set)
    timer.start()
    try:
        assert scheduler.stop(wait=True)
    finally:
        timer.cancel()
    assert scheduler.get_task(first_id).status is TaskStatus.COMPLETED
    assert scheduler.get_task(second_id).status is TaskStatus.COMPLETED
    assert scheduler.get_task(delayed_id).status is TaskStatus.CANCELLED
    assert executed == ["first", "second"]
    assert scheduler.task_queue.unfinished_tasks == 0


def test_stop_without_wait_cancels_queue_and_can_be_repeated() -> None:
    scheduler = make_scheduler()
    release = threading.Event()
    running_id = scheduler.submit("running", lambda: release.wait(1.0))
    queued_id = scheduler.submit("queued", lambda: None)
    scheduler.start()
    assert wait_until(
        lambda: scheduler.get_task(running_id).status is TaskStatus.RUNNING
    )
    assert not scheduler.stop(wait=False)
    assert scheduler.get_task(queued_id).status is TaskStatus.CANCELLED
    release.set()
    assert wait_until(
        lambda: not any(worker.is_alive() for worker in scheduler.workers)
    )
    assert scheduler.stop()


def test_stop_timeout_cancels_still_queued_work() -> None:
    scheduler = make_scheduler()
    release = threading.Event()
    running_id = scheduler.submit("running", lambda: release.wait(1.0))
    queued_id = scheduler.submit("queued", lambda: None)
    scheduler.start()
    assert wait_until(
        lambda: scheduler.get_task(running_id).status is TaskStatus.RUNNING
    )
    assert wait_until(lambda: scheduler.get_task(queued_id)._queued)
    assert not scheduler.stop(wait=True, timeout=0)
    assert scheduler.get_task(queued_id).status is TaskStatus.CANCELLED
    release.set()
    assert wait_until(
        lambda: not any(worker.is_alive() for worker in scheduler.workers)
    )
    assert scheduler.stop()


def test_stop_from_worker_is_bounded_and_reports_live_thread() -> None:
    scheduler = make_scheduler()
    results: list[bool] = []
    task_id = scheduler.submit(
        "stop",
        lambda: results.append(scheduler.stop(wait=True, timeout=0)),
    )
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    assert results == [False]
    assert wait_until(
        lambda: not any(worker.is_alive() for worker in scheduler.workers)
    )
    assert scheduler.stop()


def test_small_queue_eventually_executes_all_tasks() -> None:
    scheduler = make_scheduler(max_queue_size=1)
    executed: list[int] = []
    for value in range(8):
        scheduler.submit(str(value), executed.append, args=(value,))
    scheduler.start()
    assert scheduler.wait_for_all(2.0)
    assert executed == list(range(8))
    assert scheduler.stop()


def test_scheduler_loop_recovers_from_internal_error() -> None:
    logger = FalseyLogger()
    scheduler = make_scheduler(logger=logger)
    original = scheduler._dispatch_ready_tasks
    calls = 0

    def flaky_dispatch() -> float:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("dispatch")
        return original()

    scheduler._dispatch_ready_tasks = flaky_dispatch
    task_id = scheduler.submit("task", lambda: "ok")
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    assert scheduler.get_statistics()["worker_errors"] == 1
    assert any(level == "error" for level, _ in logger.messages)
    assert scheduler.stop()


def test_worker_balances_unknown_and_malformed_queue_entries() -> None:
    logger = FalseyLogger()
    scheduler = make_scheduler(logger=logger)
    scheduler.task_queue.put_nowait((0, 0, "missing"))
    scheduler.task_queue.put_nowait((0, 1))
    scheduler.start()
    assert wait_until(lambda: scheduler.task_queue.unfinished_tasks == 0)
    assert any(level == "error" for level, _ in logger.messages)
    assert scheduler.stop()


def test_idle_worker_poll_and_direct_terminal_entries_are_balanced() -> None:
    idle = make_scheduler()
    idle.start()
    time.sleep(0.02)
    assert idle.stop()

    for index, status in enumerate(
        (TaskStatus.CANCELLED, TaskStatus.COMPLETED)
    ):
        scheduler = make_scheduler()
        task = Task(
            task_id=f"terminal-{index}",
            name="terminal",
            func=lambda: None,
            status=status,
            _queued=True,
        )
        scheduler.tasks[task.task_id] = task
        scheduler._pending_runs = 1
        scheduler.task_queue.put_nowait((0, index, task.task_id))
        scheduler._closed = True
        scheduler._worker_loop()
        assert scheduler._pending_runs == 0
        assert scheduler.task_queue.unfinished_tasks == 0


def test_worker_internal_error_marks_running_task_failed() -> None:
    scheduler = make_scheduler()

    def broken_execute(_task) -> None:
        raise RuntimeError("worker-internal")

    scheduler._execute_task = broken_execute
    task_id = scheduler.submit("task", lambda: None)
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    task = scheduler.get_task(task_id)
    assert task.status is TaskStatus.FAILED
    assert task.error == "worker-internal"
    assert scheduler.get_statistics()["worker_errors"] == 1
    assert scheduler.stop()


def test_worker_error_without_running_task_only_updates_error_counter() -> None:
    logger = FalseyLogger()
    scheduler = make_scheduler(logger=logger)
    scheduler._record_worker_error(None, RuntimeError("orphan"))
    assert scheduler.get_statistics()["worker_errors"] == 1
    assert scheduler.stop()


def test_cleanup_retains_dependencies_of_live_tasks() -> None:
    scheduler = make_scheduler()
    dependency_id = scheduler.submit("dependency", lambda: None)
    dependent_id = scheduler.submit(
        "dependent",
        lambda: None,
        delay=10,
        dependencies=[dependency_id],
    )
    extra_id = scheduler.submit("extra", lambda: None)
    scheduler.start()
    assert scheduler.wait_for_task(dependency_id, 1.0)
    assert scheduler.wait_for_task(extra_id, 1.0)
    assert scheduler.cleanup_completed_tasks(max_tasks=0) == 1
    assert scheduler.get_task(extra_id) is None
    assert scheduler.get_task(dependency_id) is not None
    assert scheduler.cancel(dependent_id)
    assert scheduler.cleanup_completed_tasks(max_tasks=0) == 2
    assert scheduler.get_task(dependency_id) is None
    assert scheduler.get_task(dependent_id) is None
    assert scheduler.stop()


def test_cleanup_does_not_remove_cancelled_task_until_queue_is_drained() -> None:
    scheduler = make_scheduler()
    task_id = scheduler.submit("task", lambda: None)
    task = scheduler.get_task(task_id)
    task._queued = True
    scheduler._pending_runs = 1
    scheduler.task_queue.put_nowait((0, task._sequence, task_id))
    assert scheduler.cancel(task_id)
    assert scheduler.cleanup_completed_tasks(max_tasks=0) == 0
    scheduler._closed = True
    scheduler._worker_loop()
    assert scheduler._pending_runs == 0
    assert scheduler.cleanup_completed_tasks(max_tasks=0) == 1
    assert scheduler.stop()


def test_default_cleanup_retention_and_reset_statistics() -> None:
    scheduler = make_scheduler(max_workers=1)
    for index in range(4):
        scheduler.submit(str(index), lambda: None)
    scheduler.start()
    assert scheduler.wait_for_all(1.0)
    assert scheduler.cleanup_completed_tasks() == 2
    assert len(scheduler.tasks) == 2
    scheduler.reset_statistics()
    statistics = scheduler.get_statistics()
    assert statistics["total_tasks"] == 0
    assert statistics["completed_tasks"] == 0
    assert statistics["successful_runs"] == 0
    assert statistics["stored_tasks"] == 2
    assert scheduler.stop()


def test_factory_context_manager_and_stop_validation() -> None:
    logger = FalseyLogger()
    scheduler = create_task_scheduler(
        logger=logger,
        config={"task_scheduler": BASE_SETTINGS},
    )
    with scheduler as active:
        task_id = active.submit("task", lambda: "ok")
        assert active.wait_for_task(task_id, 1.0)
    assert scheduler.get_task(task_id).result == "ok"
    assert scheduler._closed

    other = make_scheduler()
    with pytest.raises(TypeError, match="wait"):
        other.stop(wait=1)
    for timeout in (-1, float("nan")):
        with pytest.raises(ValueError):
            other.stop(timeout=timeout)
    assert other.stop()


def test_dispatch_not_running_and_missing_dependency_state() -> None:
    scheduler = make_scheduler()
    task_id = scheduler.submit("task", lambda: None)
    assert scheduler._dispatch_ready_tasks() == 0
    scheduler._scheduler_loop()
    scheduler.task_dependencies[task_id] = ["missing"]
    assert not scheduler._check_task_dependencies(task_id)
    scheduler.start()
    assert scheduler.wait_for_task(task_id, 1.0)
    assert scheduler.get_task(task_id).status is TaskStatus.FAILED
    assert scheduler.stop()


def test_task_dataclass_remains_directly_constructible() -> None:
    task = Task(task_id="id", name="name", func=lambda: None)
    assert task.status is TaskStatus.PENDING
    assert task.args == ()
    assert task.kwargs == {}
