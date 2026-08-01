"""Infrastructure adapter for inference-backend lifecycle alerts."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

from yolov8.core.inference.backend_observability import (
    BackendObservabilityEvent,
)


EventPublisher = Callable[[str, dict[str, Any], str], Any]
NotificationHubFactory = Callable[[], Any]


@dataclass(frozen=True, slots=True)
class BackendAlertDispatchResult:
    """Submission result for internal events and external notifications."""

    event_published: bool
    notification_submitted: bool | None


class InferenceBackendAlertDispatcher:
    """Publish correlated events and optionally submit an external notification."""

    def __init__(
        self,
        config: Any,
        *,
        logger: logging.Logger,
        event_publisher: EventPublisher | None = None,
        notification_hub_factory: NotificationHubFactory | None = None,
    ) -> None:
        self._config = config
        self._logger = logger
        self._event_publisher = event_publisher or self._publish_event
        self._notification_hub_factory = notification_hub_factory or self._notification_hub

    def dispatch(
        self,
        event: BackendObservabilityEvent,
    ) -> BackendAlertDispatchResult:
        published = False
        try:
            self._event_publisher(
                event.topic,
                event.to_payload(),
                "InferenceBackendObservability",
            )
            published = True
        except Exception as exc:
            self._logger.error(
                "Failed to publish inference backend event: incident_id=%s, " "topic=%s, error=%s",
                event.incident_id,
                event.topic,
                exc,
                exc_info=True,
            )

        if not event.notifications_enabled:
            return BackendAlertDispatchResult(published, None)

        submitted = False
        try:
            hub = self._notification_hub_factory()
            if not hub.has_ready_channel():
                self._logger.warning(
                    "Inference backend alert has no ready external channel: " "incident_id=%s, topic=%s",
                    event.incident_id,
                    event.topic,
                )
            else:
                submitted = bool(
                    hub.send(
                        rule_id=f"inference_backend_{event.kind}",
                        force=True,
                        throttle_key=f"{event.kind}:{event.incident_id}",
                        rule_name=("推理后端恢复" if event.kind == "recovered" else "推理后端降级"),
                        triggered_at=event.occurred_at,
                        matched_classes=event.message,
                        clip_path=f"关联事件 ID: {event.incident_id}",
                    )
                )
        except Exception as exc:
            self._logger.error(
                "Failed to submit inference backend notification: " "incident_id=%s, topic=%s, error=%s",
                event.incident_id,
                event.topic,
                exc,
                exc_info=True,
            )
        return BackendAlertDispatchResult(published, submitted)

    @staticmethod
    def _publish_event(
        topic: str,
        payload: dict[str, Any],
        sender: str,
    ) -> None:
        from yolov8.utils.common.event_bus import event_bus

        event_bus.publish(topic, payload, sender=sender)

    def _notification_hub(self) -> Any:
        from yolov8.apps.notification_hub import NotificationHub

        return NotificationHub.instance(self._config)


__all__ = [
    "BackendAlertDispatchResult",
    "InferenceBackendAlertDispatcher",
]
