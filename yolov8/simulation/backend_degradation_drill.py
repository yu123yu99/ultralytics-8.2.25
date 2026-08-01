"""Hardware-free release drill for inference-backend degradation handling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import time
from typing import Any, Callable

from yolov8.core.inference.backend_alert_dispatcher import (
    InferenceBackendAlertDispatcher,
)
from yolov8.core.inference.backend_metrics import build_backend_metrics_summary
from yolov8.core.inference.backend_observability import (
    BackendObservabilityMonitor,
    BackendObservabilitySettings,
)
from yolov8.core.inference.backend_policy import BackendPolicySelection
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendCandidate,
    ProductionBackendPolicySettings,
)
from yolov8.core.inference.backend_recovery import BackendRecoverySettings
from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)


_CONTRACT_CONSUMERS = ("rest", "grpc", "gui")
_REQUIRED_STATUS_FIELDS = frozenset(
    {
        "backend",
        "device",
        "model_path",
        "admission",
        "acceptance",
        "degraded",
        "policy_managed",
        "recovery",
        "observability",
    }
)


def _silent_simulation_logger() -> logging.Logger:
    """Keep expected simulated transitions out of operational log streams."""

    logger = logging.Logger(f"{__name__}.silent")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


class BackendDegradationDrillError(ValueError):
    """Raised when the configured policy cannot exercise the safe drill."""


@dataclass(frozen=True, slots=True)
class BackendDegradationDrillCheck:
    """One independently inspectable drill assertion."""

    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackendDegradationDrillReport:
    """JSON-safe evidence produced by a local degradation drill."""

    passed: bool
    production_candidate: dict[str, Any]
    emergency_candidate: dict[str, Any]
    thresholds: dict[str, Any]
    degraded_status: dict[str, Any]
    recovered_status: dict[str, Any]
    degraded_metrics: dict[str, Any]
    recovered_metrics: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    notifications: tuple[dict[str, Any], ...]
    checks: tuple[BackendDegradationDrillCheck, ...]
    safety: dict[str, bool]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "production_candidate": dict(self.production_candidate),
            "emergency_candidate": dict(self.emergency_candidate),
            "thresholds": dict(self.thresholds),
            "degraded_status": dict(self.degraded_status),
            "recovered_status": dict(self.recovered_status),
            "degraded_metrics": dict(self.degraded_metrics),
            "recovered_metrics": dict(self.recovered_metrics),
            "events": [dict(event) for event in self.events],
            "notifications": [dict(item) for item in self.notifications],
            "checks": [check.as_dict() for check in self.checks],
            "safety": dict(self.safety),
        }


class _VirtualClock:
    """Advance configured thresholds instantly without sleeping."""

    def __init__(self, wall_time: float) -> None:
        self._monotonic = 0.0
        self._wall_time = float(wall_time)

    def monotonic(self) -> float:
        return self._monotonic

    def wall_time(self) -> float:
        return self._wall_time

    def advance(self, seconds: float) -> None:
        delta = max(float(seconds), 0.0)
        self._monotonic += delta
        self._wall_time += delta


class _SimulatedBackendRuntime:
    """Minimal runtime surface consumed by the canonical status builder."""

    def __init__(
        self,
        candidate: ProductionBackendCandidate,
        *,
        degraded: bool,
        recovery_enabled: bool,
    ) -> None:
        self.backend_observability_status: dict[str, Any] = {}
        self.backend_recovery_status: dict[str, Any] = {}
        self.backend_policy_status: BackendPolicySelection
        self.active_backend = ""
        self.active_backend_device = ""
        self.active_model_path = ""
        self.select(
            candidate,
            degraded=degraded,
            recovery_enabled=recovery_enabled,
        )

    def select(
        self,
        candidate: ProductionBackendCandidate,
        *,
        degraded: bool,
        recovery_enabled: bool,
    ) -> None:
        self.backend_policy_status = BackendPolicySelection(
            candidate=candidate,
            degraded=degraded,
            attempts=(),
        )
        self.active_backend = candidate.backend
        self.active_backend_device = candidate.device
        self.active_model_path = str(candidate.artifact)
        self.backend_recovery_status = {
            "enabled": recovery_enabled,
            "state": "retry_scheduled" if degraded else "recovered",
            "attempt_count": 0,
            "consecutive_failures": 0,
            "last_attempt_at": "",
            "next_attempt_at": "",
            "last_error": "",
            "recovered_at": "",
        }


class _InMemoryNotificationHub:
    """Notification adapter that records submissions without external I/O."""

    def __init__(self) -> None:
        self.submissions: list[dict[str, Any]] = []

    @staticmethod
    def has_ready_channel() -> bool:
        return True

    def send(self, **payload: Any) -> bool:
        self.submissions.append(dict(payload))
        return True


class BackendDegradationDrillRunner:
    """Exercise fallback alerts, cooldown and recovery without model I/O."""

    def __init__(
        self,
        config: Any,
        *,
        logger: logging.Logger | None = None,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._logger = logger if logger is not None else _silent_simulation_logger()
        self._wall_clock = wall_clock

    def run(self) -> BackendDegradationDrillReport:
        policy, recovery, observability = self._load_settings()
        production = self._select_candidate(policy, admission="production")
        emergency = self._select_candidate(policy, admission="emergency")
        clock = _VirtualClock(self._wall_clock())
        published_events: list[dict[str, Any]] = []
        notification_hub = _InMemoryNotificationHub()

        def publish_event(
            topic: str,
            payload: dict[str, Any],
            sender: str,
        ) -> None:
            published_events.append(
                {
                    "topic": topic,
                    "sender": sender,
                    "payload": dict(payload),
                }
            )

        dispatcher = InferenceBackendAlertDispatcher(
            self._config,
            logger=self._logger,
            event_publisher=publish_event,
            notification_hub_factory=lambda: notification_hub,
        )
        monitor = BackendObservabilityMonitor(
            observability,
            event_sink=dispatcher.dispatch,
            logger=self._logger,
            monotonic=clock.monotonic,
            wall_clock=clock.wall_time,
            auto_start=False,
            runtime_id="backend-degradation-drill",
        )
        runtime = _SimulatedBackendRuntime(
            emergency,
            degraded=True,
            recovery_enabled=recovery.enabled,
        )

        try:
            monitor.observe(build_backend_runtime_status(runtime))
            incident_id = monitor.snapshot().incident_id
            if not published_events:
                clock.advance(observability.degraded_alert_after_sec)
                monitor.poll()
            first_alert_count = _event_count(
                published_events,
                kind="degraded",
            )

            monitor.poll()
            runtime.backend_recovery_status.update(
                {
                    "state": "retry_scheduled",
                    "attempt_count": observability.recovery_failure_threshold,
                    "consecutive_failures": (observability.recovery_failure_threshold),
                    "last_error": "simulated production backend failure",
                }
            )
            monitor.observe(build_backend_runtime_status(runtime))
            cooldown_alert_count = _event_count(
                published_events,
                kind="degraded",
            )

            clock.advance(observability.alert_cooldown_sec)
            monitor.poll()
            repeated_alert_count = _event_count(
                published_events,
                kind="degraded",
            )

            runtime.backend_observability_status = monitor.snapshot().to_dict()
            degraded_status = build_backend_runtime_status(runtime)
            degraded_metrics = build_backend_metrics_summary([degraded_status])

            runtime.select(
                production,
                degraded=False,
                recovery_enabled=recovery.enabled,
            )
            runtime.backend_recovery_status.update(
                {
                    "state": "recovered",
                    "attempt_count": observability.recovery_failure_threshold,
                    "recovered_at": monitor.snapshot().updated_at,
                }
            )
            monitor.observe(build_backend_runtime_status(runtime))
            runtime.backend_observability_status = monitor.snapshot().to_dict()
            recovered_status = build_backend_runtime_status(runtime)
            recovered_metrics = build_backend_metrics_summary([recovered_status])
        finally:
            monitor.close()

        checks = self._build_checks(
            incident_id=incident_id,
            first_alert_count=first_alert_count,
            cooldown_alert_count=cooldown_alert_count,
            repeated_alert_count=repeated_alert_count,
            events=published_events,
            notifications=notification_hub.submissions,
            degraded_status=degraded_status,
            recovered_status=recovered_status,
            degraded_metrics=degraded_metrics,
            recovered_metrics=recovered_metrics,
        )
        safety = {
            "model_loaded": False,
            "model_artifact_loaded": False,
            "network_accessed": False,
            "external_notification_sent": False,
            "virtual_clock_used": True,
        }
        return BackendDegradationDrillReport(
            passed=all(check.passed for check in checks),
            production_candidate=_candidate_summary(production),
            emergency_candidate=_candidate_summary(emergency),
            thresholds={
                "degraded_alert_after_sec": (observability.degraded_alert_after_sec),
                "alert_cooldown_sec": observability.alert_cooldown_sec,
                "recovery_failure_threshold": (observability.recovery_failure_threshold),
            },
            degraded_status=degraded_status,
            recovered_status=recovered_status,
            degraded_metrics=degraded_metrics,
            recovered_metrics=recovered_metrics,
            events=tuple(published_events),
            notifications=tuple(notification_hub.submissions),
            checks=checks,
            safety=safety,
        )

    def _load_settings(
        self,
    ) -> tuple[ProductionBackendPolicySettings, BackendRecoverySettings, BackendObservabilitySettings,]:
        policy = ProductionBackendPolicySettings.from_config(self._config)
        recovery = BackendRecoverySettings.from_config(self._config)
        observability = BackendObservabilitySettings.from_config(self._config)
        requirements = {
            "inference.backend_policy.enabled": policy.enabled,
            "inference.backend_policy.enable_emergency_fallback": (policy.enable_emergency_fallback),
            "inference.backend_policy.recovery.enabled": recovery.enabled,
            "inference.backend_policy.observability.enabled": (observability.enabled),
            "inference.backend_policy.observability.notifications_enabled": (observability.notifications_enabled),
            "inference.backend_policy.observability.emit_recovery_notification": (
                observability.emit_recovery_notification
            ),
        }
        disabled = [key for key, enabled in requirements.items() if not enabled]
        if disabled:
            raise BackendDegradationDrillError("本地降级演练所需配置未启用: " + ", ".join(disabled))
        return policy, recovery, observability

    @staticmethod
    def _select_candidate(
        policy: ProductionBackendPolicySettings,
        *,
        admission: str,
    ) -> ProductionBackendCandidate:
        for candidate in policy.candidates:
            if not candidate.enabled or candidate.admission != admission:
                continue
            if admission == "production" and candidate.acceptance != "passed":
                continue
            return candidate
        raise BackendDegradationDrillError(f"没有可用于演练的已启用 {admission} 后端候选")

    @staticmethod
    def _build_checks(
        *,
        incident_id: str,
        first_alert_count: int,
        cooldown_alert_count: int,
        repeated_alert_count: int,
        events: list[dict[str, Any]],
        notifications: list[dict[str, Any]],
        degraded_status: dict[str, Any],
        recovered_status: dict[str, Any],
        degraded_metrics: dict[str, Any],
        recovered_metrics: dict[str, Any],
    ) -> tuple[BackendDegradationDrillCheck, ...]:
        degraded_events = _events_for_kind(events, kind="degraded")
        recovered_events = _events_for_kind(events, kind="recovered")
        correlated = bool(
            incident_id and recovered_events and recovered_events[-1]["payload"].get("incident_id") == incident_id
        )
        contract_complete = all(
            _REQUIRED_STATUS_FIELDS.issubset(status) for status in (degraded_status, recovered_status)
        )
        checks = (
            BackendDegradationDrillCheck(
                name="emergency_fallback",
                passed=(degraded_status.get("admission") == "emergency" and degraded_status.get("degraded") is True),
                detail="正式后端故障后进入已配置的应急候选",
            ),
            BackendDegradationDrillCheck(
                name="first_degradation_alert",
                passed=first_alert_count == 1,
                detail=f"阈值到达时降级事件数={first_alert_count}",
            ),
            BackendDegradationDrillCheck(
                name="cooldown_deduplication",
                passed=cooldown_alert_count == first_alert_count,
                detail=("冷却窗口内再次轮询并触发失败阈值后，" f"降级事件数={cooldown_alert_count}"),
            ),
            BackendDegradationDrillCheck(
                name="cooldown_release",
                passed=(repeated_alert_count == first_alert_count + 1 and len(degraded_events) == repeated_alert_count),
                detail=f"冷却结束后降级事件数={repeated_alert_count}",
            ),
            BackendDegradationDrillCheck(
                name="correlated_recovery",
                passed=len(recovered_events) == 1 and correlated,
                detail=("恢复事件沿用降级事件 incident_id=" f"{incident_id or '<missing>'}"),
            ),
            BackendDegradationDrillCheck(
                name="production_restored",
                passed=(
                    recovered_status.get("admission") == "production"
                    and recovered_status.get("acceptance") == "passed"
                    and recovered_status.get("degraded") is False
                    and recovered_status.get("recovery", {}).get("state") == "recovered"
                ),
                detail="恢复后回到验收通过的正式候选",
            ),
            BackendDegradationDrillCheck(
                name="local_notifications",
                passed=len(notifications) == len(events) == 3,
                detail=(f"内存通知数={len(notifications)}，内部事件数={len(events)}"),
            ),
            BackendDegradationDrillCheck(
                name="metrics_transition",
                passed=(
                    degraded_metrics.get("degraded_engine_count") == 1
                    and degraded_metrics.get("active_incident_count") == 1
                    and recovered_metrics.get("degraded_engine_count") == 0
                    and recovered_metrics.get("active_incident_count") == 0
                    and recovered_metrics.get("recovery_success_count_total") == 1
                ),
                detail="聚合指标从降级且有事件恢复为健康且无活动事件",
            ),
            BackendDegradationDrillCheck(
                name="canonical_consumer_contract",
                passed=contract_complete,
                detail=("共享状态契约字段完整，供 " + "/".join(_CONTRACT_CONSUMERS) + " 使用"),
            ),
        )
        return checks


def _candidate_summary(
    candidate: ProductionBackendCandidate,
) -> dict[str, Any]:
    return {
        "backend": candidate.backend,
        "artifact": str(candidate.artifact),
        "device": candidate.device,
        "admission": candidate.admission,
        "acceptance": candidate.acceptance,
        "enabled": candidate.enabled,
    }


def _events_for_kind(
    events: list[dict[str, Any]],
    *,
    kind: str,
) -> list[dict[str, Any]]:
    return [event for event in events if event.get("payload", {}).get("event_type") == kind]


def _event_count(events: list[dict[str, Any]], *, kind: str) -> int:
    return len(_events_for_kind(events, kind=kind))


def run_backend_degradation_drill(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> BackendDegradationDrillReport:
    """Run the safe local scenario using the project's configured policy."""

    return BackendDegradationDrillRunner(config, logger=logger).run()


__all__ = [
    "BackendDegradationDrillCheck",
    "BackendDegradationDrillError",
    "BackendDegradationDrillReport",
    "BackendDegradationDrillRunner",
    "run_backend_degradation_drill",
]
