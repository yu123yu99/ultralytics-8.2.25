from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

from yolov8.core.inference.backend_observability import (
    BackendObservabilityMonitor,
    BackendObservabilitySettings,
    DEGRADED_EVENT_TOPIC,
    RECOVERED_EVENT_TOPIC,
)


class FakeClock:
    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _settings(**overrides) -> BackendObservabilitySettings:
    values = {
        "enabled": True,
        "notifications_enabled": True,
        "degraded_alert_after_sec": 10.0,
        "alert_cooldown_sec": 30.0,
        "recovery_failure_threshold": 3,
        "emit_recovery_notification": True,
        "shutdown_timeout_sec": 1.0,
    }
    values.update(overrides)
    return BackendObservabilitySettings(**values)


def _status(
    *,
    degraded: bool,
    recovery_state: str,
    failures: int = 0,
    attempts: int = 0,
) -> dict:
    return {
        "backend": "openvino" if degraded else "pytorch",
        "device": "cpu" if degraded else "cuda:0",
        "admission": "emergency" if degraded else "production",
        "acceptance": "failed" if degraded else "passed",
        "degraded": degraded,
        "policy_managed": True,
        "recovery": {
            "state": recovery_state,
            "attempt_count": attempts,
            "consecutive_failures": failures,
        },
    }


def test_observability_settings_are_loaded_from_unified_config() -> None:
    settings = BackendObservabilitySettings.from_config(
        {
            "inference": {
                "backend_policy": {
                    "observability": {
                        "enabled": True,
                        "notifications_enabled": True,
                        "degraded_alert_after_sec": 120.0,
                        "alert_cooldown_sec": 900.0,
                        "recovery_failure_threshold": 3,
                        "emit_recovery_notification": True,
                        "shutdown_timeout_sec": 1.0,
                    }
                }
            }
        }
    )

    assert settings == _settings(
        degraded_alert_after_sec=120.0,
        alert_cooldown_sec=900.0,
    )


def test_disabled_observability_does_not_require_alert_parameters() -> None:
    settings = BackendObservabilitySettings.from_config(
        {"inference": {"backend_policy": {"observability": {"enabled": False}}}}
    )

    assert settings.enabled is False
    assert settings.notifications_enabled is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("notifications_enabled", "yes"),
        ("degraded_alert_after_sec", -1),
        ("alert_cooldown_sec", 0),
        ("recovery_failure_threshold", 0),
        ("emit_recovery_notification", "yes"),
        ("shutdown_timeout_sec", -1),
    ],
)
def test_observability_settings_reject_invalid_values(key, value) -> None:
    payload = {
        "enabled": True,
        "notifications_enabled": True,
        "degraded_alert_after_sec": 10.0,
        "alert_cooldown_sec": 30.0,
        "recovery_failure_threshold": 3,
        "emit_recovery_notification": True,
        "shutdown_timeout_sec": 1.0,
    }
    payload[key] = value

    with pytest.raises(ValueError):
        BackendObservabilitySettings.from_config({"inference": {"backend_policy": {"observability": payload}}})


def test_monitor_deduplicates_alerts_and_correlates_recovery() -> None:
    clock = FakeClock()
    events = []

    def sink(event):
        events.append(event)
        return SimpleNamespace(notification_submitted=True)

    monitor = BackendObservabilityMonitor(
        _settings(),
        event_sink=sink,
        logger=logging.getLogger("test-backend-observability"),
        monotonic=clock,
        wall_clock=clock,
        auto_start=False,
        runtime_id="runtime-1",
    )

    monitor.observe(_status(degraded=True, recovery_state="scheduled"))
    incident_id = monitor.snapshot().incident_id
    assert incident_id
    assert events == []

    clock.advance(10.0)
    first_alert = monitor.poll()
    assert first_alert is not None
    assert first_alert.topic == DEGRADED_EVENT_TOPIC
    assert first_alert.incident_id == incident_id

    assert monitor.poll() is None
    assert len(events) == 1

    clock.advance(30.0)
    repeated_alert = monitor.poll()
    assert repeated_alert is not None
    assert repeated_alert.incident_id == incident_id

    monitor.observe(
        _status(
            degraded=False,
            recovery_state="recovered",
            attempts=2,
        )
    )

    assert [event.topic for event in events] == [
        DEGRADED_EVENT_TOPIC,
        DEGRADED_EVENT_TOPIC,
        RECOVERED_EVENT_TOPIC,
    ]
    assert events[-1].incident_id == incident_id
    snapshot = monitor.snapshot()
    assert snapshot.state == "healthy"
    assert snapshot.incident_id == ""
    assert snapshot.last_incident_id == incident_id
    assert snapshot.degradation_count_total == 1
    assert snapshot.recovery_success_count_total == 1
    assert snapshot.alert_emitted_count_total == 2
    assert snapshot.alert_suppressed_count_total >= 2
    assert snapshot.notification_submitted_count_total == 3


def test_recovery_failure_threshold_can_trigger_alert_before_duration() -> None:
    clock = FakeClock()
    events = []
    monitor = BackendObservabilityMonitor(
        _settings(degraded_alert_after_sec=100.0),
        event_sink=lambda event: events.append(event),
        logger=logging.getLogger("test-backend-failure-threshold"),
        monotonic=clock,
        wall_clock=clock,
        auto_start=False,
    )

    monitor.observe(
        _status(
            degraded=True,
            recovery_state="retry_scheduled",
            failures=3,
            attempts=3,
        )
    )

    assert len(events) == 1
    assert events[0].reason == "recovery_failure_threshold"


def test_short_degradation_does_not_emit_orphan_recovery_notification() -> None:
    clock = FakeClock()
    events = []
    monitor = BackendObservabilityMonitor(
        _settings(degraded_alert_after_sec=100.0),
        event_sink=lambda event: events.append(event),
        logger=logging.getLogger("test-short-backend-degradation"),
        monotonic=clock,
        wall_clock=clock,
        auto_start=False,
    )

    monitor.observe(_status(degraded=True, recovery_state="scheduled"))
    clock.advance(5.0)
    monitor.observe(_status(degraded=False, recovery_state="recovered"))

    assert events == []
    assert monitor.snapshot().recovery_success_count_total == 1


def test_monitor_worker_alerts_without_status_polling() -> None:
    emitted = threading.Event()
    monitor = BackendObservabilityMonitor(
        _settings(
            notifications_enabled=False,
            degraded_alert_after_sec=0.01,
            alert_cooldown_sec=1.0,
        ),
        event_sink=lambda _event: emitted.set(),
        logger=logging.getLogger("test-backend-observability-worker"),
    )
    try:
        monitor.observe(_status(degraded=True, recovery_state="disabled"))
        assert emitted.wait(1.0)
    finally:
        monitor.close()

    assert monitor.snapshot().state == "closed"
