"""Observability state and alert policy for degraded inference backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any
from uuid import uuid4


_CONFIG_PREFIX = "inference.backend_policy.observability"
_MISSING = object()

DEGRADED_EVENT_TOPIC = "INFERENCE_BACKEND_DEGRADED"
RECOVERED_EVENT_TOPIC = "INFERENCE_BACKEND_RECOVERED"


def _config_get(config: Any, key: str, default: Any = _MISSING) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        return default
    try:
        return config.get(key, default)
    except TypeError:
        try:
            return config.get(key, default=default)
        except TypeError:
            value = config.get(key)
            return default if value is None else value


def _required_value(config: Any, key: str) -> Any:
    value = _config_get(config, key)
    if value is _MISSING:
        raise ValueError(f"{key} is required when {_CONFIG_PREFIX}.enabled is true")
    return value


def _required_bool(config: Any, key: str) -> bool:
    value = _required_value(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _required_float(
    config: Any,
    key: str,
    *,
    allow_zero: bool,
) -> float:
    value = _required_value(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    valid = parsed >= 0.0 if allow_zero else parsed > 0.0
    if not valid or parsed != parsed or parsed == float("inf"):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be a finite {qualifier} number")
    return parsed


def _required_positive_int(config: Any, key: str) -> int:
    value = _required_value(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if parsed <= 0 or parsed != value:
        raise ValueError(f"{key} must be a positive integer")
    return parsed


def _timestamp(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat()


def _text(value: Any) -> str:
    return str(value).strip() if value not in (None, "") else ""


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(int(value), 0)
    except (TypeError, ValueError, OverflowError):
        return 0


@dataclass(frozen=True, slots=True)
class BackendObservabilitySettings:
    """Validated alert thresholds loaded from the unified configuration."""

    enabled: bool
    notifications_enabled: bool
    degraded_alert_after_sec: float
    alert_cooldown_sec: float
    recovery_failure_threshold: int
    emit_recovery_notification: bool
    shutdown_timeout_sec: float

    @classmethod
    def from_config(cls, config: Any) -> "BackendObservabilitySettings":
        enabled_value = _config_get(config, f"{_CONFIG_PREFIX}.enabled", False)
        if not isinstance(enabled_value, bool):
            raise ValueError(f"{_CONFIG_PREFIX}.enabled must be a boolean")
        if not enabled_value:
            return cls(
                enabled=False,
                notifications_enabled=False,
                degraded_alert_after_sec=0.0,
                alert_cooldown_sec=0.0,
                recovery_failure_threshold=1,
                emit_recovery_notification=False,
                shutdown_timeout_sec=0.0,
            )
        return cls(
            enabled=True,
            notifications_enabled=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.notifications_enabled",
            ),
            degraded_alert_after_sec=_required_float(
                config,
                f"{_CONFIG_PREFIX}.degraded_alert_after_sec",
                allow_zero=True,
            ),
            alert_cooldown_sec=_required_float(
                config,
                f"{_CONFIG_PREFIX}.alert_cooldown_sec",
                allow_zero=False,
            ),
            recovery_failure_threshold=_required_positive_int(
                config,
                f"{_CONFIG_PREFIX}.recovery_failure_threshold",
            ),
            emit_recovery_notification=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.emit_recovery_notification",
            ),
            shutdown_timeout_sec=_required_float(
                config,
                f"{_CONFIG_PREFIX}.shutdown_timeout_sec",
                allow_zero=True,
            ),
        )


@dataclass(frozen=True, slots=True)
class BackendObservabilitySnapshot:
    """JSON-safe metrics for one inference-engine instance."""

    enabled: bool
    notifications_enabled: bool
    degraded_alert_after_sec: float
    alert_cooldown_sec: float
    recovery_failure_threshold: int
    state: str
    runtime_id: str
    incident_id: str
    last_incident_id: str
    degraded_since: str
    degraded_duration_sec: float
    backend: str
    device: str
    admission: str
    acceptance: str
    recovery_state: str
    recovery_attempt_count: int
    recovery_consecutive_failures: int
    degradation_count_total: int
    recovery_success_count_total: int
    alert_emitted_count_total: int
    alert_suppressed_count_total: int
    notification_submitted_count_total: int
    notification_failed_count_total: int
    last_alert_at: str
    last_recovered_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackendObservabilityEvent:
    """Correlated degradation or recovery event emitted by the monitor."""

    topic: str
    kind: str
    severity: str
    runtime_id: str
    incident_id: str
    occurred_at: str
    reason: str
    message: str
    notifications_enabled: bool
    status: dict[str, Any]
    metrics: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return {
            "event_type": self.kind,
            "severity": self.severity,
            "runtime_id": self.runtime_id,
            "incident_id": self.incident_id,
            "task_id": self.incident_id,
            "occurred_at": self.occurred_at,
            "reason": self.reason,
            "message": self.message,
            "status": dict(self.status),
            "metrics": dict(self.metrics),
        }


EventSink = Callable[[BackendObservabilityEvent], Any]


class BackendObservabilityMonitor:
    """Track degradation metrics and emit deduplicated lifecycle alerts."""

    def __init__(
        self,
        settings: BackendObservabilitySettings,
        *,
        event_sink: EventSink,
        logger: logging.Logger,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        auto_start: bool = True,
        runtime_id: str | None = None,
    ) -> None:
        self.settings = settings
        self._event_sink = event_sink
        self._logger = logger
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._closed = False
        self._runtime_id = runtime_id or uuid4().hex
        self._state = "inactive"
        self._degraded = False
        self._incident_id = ""
        self._last_incident_id = ""
        self._degraded_since = ""
        self._degraded_started_monotonic: float | None = None
        self._backend = ""
        self._device = ""
        self._admission = ""
        self._acceptance = ""
        self._recovery_state = "not_applicable"
        self._recovery_attempt_count = 0
        self._recovery_consecutive_failures = 0
        self._degradation_count_total = 0
        self._recovery_success_count_total = 0
        self._alert_emitted_count_total = 0
        self._alert_suppressed_count_total = 0
        self._notification_submitted_count_total = 0
        self._notification_failed_count_total = 0
        self._last_alert_at = ""
        self._last_alert_monotonic: float | None = None
        self._incident_alert_emitted = False
        self._last_recovered_at = ""
        self._updated_at = _timestamp(self._wall_clock())
        if settings.enabled and auto_start:
            self._worker = threading.Thread(
                target=self._run,
                name=f"backend-observability-{self._runtime_id[:8]}",
                daemon=True,
            )
            self._worker.start()

    def observe(self, status: Mapping[str, Any]) -> BackendObservabilitySnapshot:
        """Apply one backend/recovery snapshot and evaluate alert transitions."""

        recovery = status.get("recovery")
        recovery_status = recovery if isinstance(recovery, Mapping) else {}
        degraded = bool(status.get("degraded", False))
        policy_managed = bool(status.get("policy_managed", True))
        now_monotonic = self._monotonic()
        now_wall = self._wall_clock()
        recovered_event: BackendObservabilityEvent | None = None

        with self._lock:
            if self._closed:
                return self._snapshot_locked(now_monotonic)
            was_degraded = self._degraded
            previous_incident_id = self._incident_id
            self._backend = _text(status.get("backend"))
            self._device = _text(status.get("device"))
            self._admission = _text(status.get("admission"))
            self._acceptance = _text(status.get("acceptance"))
            self._recovery_state = _text(recovery_status.get("state")) or "unknown"
            self._recovery_attempt_count = _non_negative_int(recovery_status.get("attempt_count"))
            self._recovery_consecutive_failures = _non_negative_int(recovery_status.get("consecutive_failures"))

            if degraded and not was_degraded:
                self._degraded = True
                self._state = "degraded"
                self._incident_id = uuid4().hex
                self._last_incident_id = self._incident_id
                self._degraded_since = _timestamp(now_wall)
                self._degraded_started_monotonic = now_monotonic
                self._last_alert_at = ""
                self._last_alert_monotonic = None
                self._incident_alert_emitted = False
                self._degradation_count_total += 1
                self._logger.warning(
                    "Inference backend degradation started: incident_id=%s, "
                    "backend=%s, device=%s, admission=%s, acceptance=%s",
                    self._incident_id,
                    self._backend or "unknown",
                    self._device or "unknown",
                    self._admission or "unknown",
                    self._acceptance or "unknown",
                )
            elif not degraded and was_degraded:
                self._degraded = False
                self._state = "healthy" if policy_managed else "unmanaged"
                self._last_recovered_at = _timestamp(now_wall)
                self._recovery_success_count_total += 1
                if self.settings.enabled and self.settings.emit_recovery_notification and self._incident_alert_emitted:
                    recovered_event = self._build_event_locked(
                        topic=RECOVERED_EVENT_TOPIC,
                        kind="recovered",
                        severity="info",
                        reason="accepted_production_backend_restored",
                        incident_id=previous_incident_id,
                        now_monotonic=now_monotonic,
                        now_wall=now_wall,
                    )
                self._logger.info(
                    "Inference backend degradation recovered: incident_id=%s, " "backend=%s, device=%s",
                    previous_incident_id,
                    self._backend or "unknown",
                    self._device or "unknown",
                )
                self._incident_id = ""
                self._degraded_since = ""
                self._degraded_started_monotonic = None
                self._last_alert_monotonic = None
                self._incident_alert_emitted = False
            else:
                self._degraded = degraded
                self._state = "degraded" if degraded else "healthy" if policy_managed else "unmanaged"
            self._updated_at = _timestamp(now_wall)
            current_snapshot = self._snapshot_locked(now_monotonic)

        self._wake_event.set()
        if recovered_event is not None:
            self._dispatch(recovered_event)
        if degraded:
            self.poll(count_suppressed=True)
        return current_snapshot

    def poll(
        self,
        *,
        count_suppressed: bool = True,
    ) -> BackendObservabilityEvent | None:
        """Evaluate thresholds immediately; useful to monitoring loops and tests."""

        now_monotonic = self._monotonic()
        now_wall = self._wall_clock()
        with self._lock:
            if self._closed or not self.settings.enabled or not self._degraded:
                return None
            degraded_duration = self._degraded_duration_locked(now_monotonic)
            duration_due = degraded_duration >= self.settings.degraded_alert_after_sec
            failures_due = self._recovery_consecutive_failures >= self.settings.recovery_failure_threshold
            if not duration_due and not failures_due:
                if count_suppressed:
                    self._alert_suppressed_count_total += 1
                return None
            if self._last_alert_monotonic is not None:
                since_last_alert = now_monotonic - self._last_alert_monotonic
                if since_last_alert < self.settings.alert_cooldown_sec:
                    if count_suppressed:
                        self._alert_suppressed_count_total += 1
                    return None

            reason = "recovery_failure_threshold" if failures_due else "degraded_duration_threshold"
            self._last_alert_monotonic = now_monotonic
            self._last_alert_at = _timestamp(now_wall)
            self._incident_alert_emitted = True
            self._alert_emitted_count_total += 1
            self._updated_at = _timestamp(now_wall)
            event = self._build_event_locked(
                topic=DEGRADED_EVENT_TOPIC,
                kind="degraded",
                severity="warning",
                reason=reason,
                incident_id=self._incident_id,
                now_monotonic=now_monotonic,
                now_wall=now_wall,
            )

        self._dispatch(event)
        return event

    def snapshot(self) -> BackendObservabilitySnapshot:
        with self._lock:
            return self._snapshot_locked(self._monotonic())

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._state = "closed"
            self._updated_at = _timestamp(self._wall_clock())
            worker = self._worker
            self._worker = None
        self._stop_event.set()
        self._wake_event.set()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=self.settings.shutdown_timeout_sec)
            if worker.is_alive():
                self._logger.warning("Inference backend observability worker did not stop within timeout")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            delay = self._next_evaluation_delay()
            signaled = self._wake_event.wait(timeout=delay)
            self._wake_event.clear()
            if self._stop_event.is_set():
                return
            if signaled or delay is not None:
                self.poll(count_suppressed=False)

    def _next_evaluation_delay(self) -> float | None:
        now = self._monotonic()
        with self._lock:
            if self._closed or not self.settings.enabled or not self._degraded:
                return None
            if self._last_alert_monotonic is not None:
                return max(
                    self.settings.alert_cooldown_sec - (now - self._last_alert_monotonic),
                    0.0,
                )
            if self._recovery_consecutive_failures >= self.settings.recovery_failure_threshold:
                return 0.0
            return max(
                self.settings.degraded_alert_after_sec - self._degraded_duration_locked(now),
                0.0,
            )

    def _dispatch(self, event: BackendObservabilityEvent) -> None:
        submitted: bool | None = None
        try:
            result = self._event_sink(event)
            submitted = getattr(result, "notification_submitted", None)
        except Exception as exc:
            self._logger.error(
                "Inference backend observability event dispatch failed: " "incident_id=%s, topic=%s, error=%s",
                event.incident_id,
                event.topic,
                exc,
                exc_info=True,
            )
        if not event.notifications_enabled:
            return
        with self._lock:
            if submitted is True:
                self._notification_submitted_count_total += 1
            else:
                self._notification_failed_count_total += 1

    def _build_event_locked(
        self,
        *,
        topic: str,
        kind: str,
        severity: str,
        reason: str,
        incident_id: str,
        now_monotonic: float,
        now_wall: float,
    ) -> BackendObservabilityEvent:
        metrics = self._snapshot_locked(now_monotonic).to_dict()
        status = {
            "backend": self._backend,
            "device": self._device,
            "admission": self._admission,
            "acceptance": self._acceptance,
            "degraded": self._degraded,
            "recovery": {
                "state": self._recovery_state,
                "attempt_count": self._recovery_attempt_count,
                "consecutive_failures": self._recovery_consecutive_failures,
            },
        }
        if kind == "recovered":
            message = (
                "推理后端已恢复到验收通过的正式候选："
                f"backend={self._backend or 'unknown'}, "
                f"device={self._device or 'unknown'}, incident_id={incident_id}"
            )
        else:
            message = (
                "推理后端持续处于应急降级状态："
                f"backend={self._backend or 'unknown'}, "
                f"device={self._device or 'unknown'}, "
                f"recovery_failures={self._recovery_consecutive_failures}, "
                f"incident_id={incident_id}"
            )
        return BackendObservabilityEvent(
            topic=topic,
            kind=kind,
            severity=severity,
            runtime_id=self._runtime_id,
            incident_id=incident_id,
            occurred_at=_timestamp(now_wall),
            reason=reason,
            message=message,
            notifications_enabled=self.settings.notifications_enabled,
            status=status,
            metrics=metrics,
        )

    def _snapshot_locked(
        self,
        now_monotonic: float,
    ) -> BackendObservabilitySnapshot:
        return BackendObservabilitySnapshot(
            enabled=self.settings.enabled,
            notifications_enabled=self.settings.notifications_enabled,
            degraded_alert_after_sec=self.settings.degraded_alert_after_sec,
            alert_cooldown_sec=self.settings.alert_cooldown_sec,
            recovery_failure_threshold=self.settings.recovery_failure_threshold,
            state=self._state,
            runtime_id=self._runtime_id,
            incident_id=self._incident_id,
            last_incident_id=self._last_incident_id,
            degraded_since=self._degraded_since,
            degraded_duration_sec=round(
                self._degraded_duration_locked(now_monotonic),
                3,
            ),
            backend=self._backend,
            device=self._device,
            admission=self._admission,
            acceptance=self._acceptance,
            recovery_state=self._recovery_state,
            recovery_attempt_count=self._recovery_attempt_count,
            recovery_consecutive_failures=self._recovery_consecutive_failures,
            degradation_count_total=self._degradation_count_total,
            recovery_success_count_total=self._recovery_success_count_total,
            alert_emitted_count_total=self._alert_emitted_count_total,
            alert_suppressed_count_total=self._alert_suppressed_count_total,
            notification_submitted_count_total=(self._notification_submitted_count_total),
            notification_failed_count_total=self._notification_failed_count_total,
            last_alert_at=self._last_alert_at,
            last_recovered_at=self._last_recovered_at,
            updated_at=self._updated_at,
        )

    def _degraded_duration_locked(self, now_monotonic: float) -> float:
        if not self._degraded or self._degraded_started_monotonic is None:
            return 0.0
        return max(now_monotonic - self._degraded_started_monotonic, 0.0)


def inactive_backend_observability_snapshot(
    *,
    state: str,
) -> dict[str, Any]:
    """Return the stable metrics shape for runtimes without a monitor."""

    return BackendObservabilitySnapshot(
        enabled=False,
        notifications_enabled=False,
        degraded_alert_after_sec=0.0,
        alert_cooldown_sec=0.0,
        recovery_failure_threshold=0,
        state=state,
        runtime_id="",
        incident_id="",
        last_incident_id="",
        degraded_since="",
        degraded_duration_sec=0.0,
        backend="",
        device="",
        admission="",
        acceptance="",
        recovery_state="not_applicable",
        recovery_attempt_count=0,
        recovery_consecutive_failures=0,
        degradation_count_total=0,
        recovery_success_count_total=0,
        alert_emitted_count_total=0,
        alert_suppressed_count_total=0,
        notification_submitted_count_total=0,
        notification_failed_count_total=0,
        last_alert_at="",
        last_recovered_at="",
        updated_at="",
    ).to_dict()


__all__ = [
    "BackendObservabilityEvent",
    "BackendObservabilityMonitor",
    "BackendObservabilitySettings",
    "BackendObservabilitySnapshot",
    "DEGRADED_EVENT_TOPIC",
    "RECOVERED_EVENT_TOPIC",
    "inactive_backend_observability_snapshot",
]
