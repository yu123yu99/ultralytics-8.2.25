from __future__ import annotations

import logging

from yolov8.core.inference.backend_alert_dispatcher import (
    InferenceBackendAlertDispatcher,
)
from yolov8.core.inference.backend_observability import (
    BackendObservabilityEvent,
    DEGRADED_EVENT_TOPIC,
)


class FakeNotificationHub:
    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready
        self.calls = []

    def has_ready_channel(self) -> bool:
        return self.ready

    def send(self, **kwargs) -> bool:
        self.calls.append(kwargs)
        return True


def _event(*, notifications_enabled: bool = True) -> BackendObservabilityEvent:
    return BackendObservabilityEvent(
        topic=DEGRADED_EVENT_TOPIC,
        kind="degraded",
        severity="warning",
        runtime_id="runtime-1",
        incident_id="incident-1",
        occurred_at="2026-07-31T12:00:00+00:00",
        reason="degraded_duration_threshold",
        message="backend degraded",
        notifications_enabled=notifications_enabled,
        status={"backend": "openvino", "degraded": True},
        metrics={"degraded_duration_sec": 120.0},
    )


def test_dispatcher_publishes_event_and_submits_external_notification() -> None:
    published = []
    hub = FakeNotificationHub()
    dispatcher = InferenceBackendAlertDispatcher(
        {},
        logger=logging.getLogger("test-backend-alert-dispatcher"),
        event_publisher=lambda topic, payload, sender: published.append((topic, payload, sender)),
        notification_hub_factory=lambda: hub,
    )

    result = dispatcher.dispatch(_event())

    assert result.event_published is True
    assert result.notification_submitted is True
    assert published[0][0] == DEGRADED_EVENT_TOPIC
    assert published[0][1]["task_id"] == "incident-1"
    assert published[0][2] == "InferenceBackendObservability"
    assert hub.calls[0]["force"] is True
    assert hub.calls[0]["throttle_key"] == "degraded:incident-1"


def test_dispatcher_skips_external_hub_when_notifications_are_disabled() -> None:
    dispatcher = InferenceBackendAlertDispatcher(
        {},
        logger=logging.getLogger("test-backend-alert-disabled"),
        event_publisher=lambda *_args: None,
        notification_hub_factory=lambda: (_ for _ in ()).throw(AssertionError("notification hub must not be created")),
    )

    result = dispatcher.dispatch(_event(notifications_enabled=False))

    assert result.event_published is True
    assert result.notification_submitted is None


def test_dispatcher_reports_unavailable_external_channels() -> None:
    hub = FakeNotificationHub(ready=False)
    dispatcher = InferenceBackendAlertDispatcher(
        {},
        logger=logging.getLogger("test-backend-alert-no-channel"),
        event_publisher=lambda *_args: None,
        notification_hub_factory=lambda: hub,
    )

    result = dispatcher.dispatch(_event())

    assert result.notification_submitted is False
    assert hub.calls == []
