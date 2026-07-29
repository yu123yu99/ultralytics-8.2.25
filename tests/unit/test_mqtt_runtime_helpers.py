from __future__ import annotations

import threading
import time

from yolov8.core.protocols.mqtt_config import MQTTMessage
from yolov8.core.protocols import mqtt_paho
from yolov8.core.protocols.mqtt_runtime import (
    CallbackDispatcher,
    OfflineMessageBuffer,
)


def wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def test_offline_message_buffer_supports_all_overflow_and_head_operations() -> None:
    disabled = OfflineMessageBuffer(0, "reject_new")
    first = MQTTMessage("factory/one", "1")
    assert disabled.enqueue(first) is False
    assert disabled.capacity == 0
    assert disabled.dropped == 1
    assert disabled.peek() is None
    assert disabled.pop_if_head(first) is False

    reject_new = OfflineMessageBuffer(1, "reject_new")
    second = MQTTMessage("factory/two", "2")
    assert reject_new.enqueue(first)
    assert reject_new.enqueue(second) is False
    assert reject_new.snapshot() == [first]
    assert reject_new.dropped == 1
    assert reject_new.pop_if_head(second) is False
    assert reject_new.pop_if_head(first) is True
    assert len(reject_new) == 0

    drop_oldest = OfflineMessageBuffer(1, "drop_oldest")
    assert drop_oldest.enqueue(first)
    assert drop_oldest.enqueue(second)
    assert drop_oldest.peek() is second
    assert drop_oldest.snapshot() == [second]
    assert drop_oldest.dropped == 1


def test_callback_dispatcher_runs_inline_without_worker_and_ignores_none() -> None:
    dispatcher = CallbackDispatcher(
        queue_size=1,
        poll_interval_sec=0.01,
        join_timeout_sec=0.1,
    )
    calls: list[str] = []

    assert dispatcher.dispatch(None) is False
    assert dispatcher.dispatch(calls.append, "inline") is True
    assert calls == ["inline"]
    dispatcher.dispatch(
        lambda: (_ for _ in ()).throw(RuntimeError("ignored callback error"))
    )
    dispatcher.stop()


def test_callback_dispatcher_start_is_idempotent_and_drains_before_stop() -> None:
    dispatcher = CallbackDispatcher(
        queue_size=4,
        poll_interval_sec=0.01,
        join_timeout_sec=0.2,
    )
    calls: list[int] = []
    dispatcher.start()
    thread = dispatcher.thread
    dispatcher.start()

    assert dispatcher.thread is thread
    assert dispatcher.dispatch(calls.append, 1)
    assert dispatcher.dispatch(calls.append, 2)
    dispatcher.stop()

    assert calls == [1, 2]
    assert dispatcher.thread is None


def test_callback_dispatcher_reports_full_queue_and_recovers_after_timeout() -> None:
    dispatcher = CallbackDispatcher(
        queue_size=1,
        poll_interval_sec=0.01,
        join_timeout_sec=0.01,
    )
    entered = threading.Event()
    release = threading.Event()
    drained: list[str] = []

    def blocking_callback() -> None:
        entered.set()
        release.wait(1)

    dispatcher.start()
    assert dispatcher.dispatch(blocking_callback)
    assert entered.wait(1)
    assert dispatcher.dispatch(drained.append, "queued")
    assert dispatcher.dispatch(drained.append, "dropped") is False

    dispatcher.stop()
    assert dispatcher.thread is not None
    release.set()
    wait_until(
        lambda: dispatcher.thread is not None and not dispatcher.thread.is_alive()
    )
    dispatcher.stop()
    assert dispatcher.thread is None
    assert drained == ["queued"]

    dispatcher.start()
    assert dispatcher.dispatch(drained.append, "restarted")
    dispatcher.stop()
    assert drained == ["queued", "restarted"]


def test_callback_dispatcher_can_stop_from_its_own_callback() -> None:
    dispatcher = CallbackDispatcher(
        queue_size=2,
        poll_interval_sec=0.01,
        join_timeout_sec=0.1,
    )
    stopped = threading.Event()

    def stop_inside_worker() -> None:
        dispatcher.stop()
        stopped.set()

    dispatcher.start()
    assert dispatcher.dispatch(stop_inside_worker)
    assert stopped.wait(1)
    wait_until(
        lambda: dispatcher.thread is not None and not dispatcher.thread.is_alive()
    )
    dispatcher.stop()
    assert dispatcher.thread is None


def test_paho_success_code_falls_back_when_dependency_is_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        mqtt_paho,
        "load_paho_module",
        lambda: (_ for _ in ()).throw(mqtt_paho.MQTTDependencyError("missing runtime")),
    )

    assert mqtt_paho.mqtt_success_code() == 0
