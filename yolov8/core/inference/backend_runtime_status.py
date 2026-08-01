"""Serializable runtime status for the active inference backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from yolov8.core.inference.backend_recovery import (
    inactive_recovery_snapshot,
)
from yolov8.core.inference.backend_observability import (
    inactive_backend_observability_snapshot,
)


@dataclass(frozen=True, slots=True)
class InferenceBackendRuntimeStatus:
    """Stable metadata exposed by API, gRPC, and GUI inference entrypoints."""

    backend: str
    device: str
    model_path: str
    admission: str
    acceptance: str
    degraded: bool
    policy_managed: bool
    recovery: dict[str, Any]
    observability: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_backend_runtime_status(runtime: Any) -> dict[str, Any]:
    """Build JSON-safe backend metadata without coupling consumers to policy types."""

    snapshot = _runtime_snapshot(runtime)
    selection = snapshot.get(
        "backend_policy_status",
        _safe_attr(runtime, "backend_policy_status"),
    )
    candidate = _safe_attr(selection, "candidate")
    policy_managed = selection is not None and candidate is not None
    degraded = (
        bool(_safe_attr(selection, "degraded"))
        if policy_managed
        else False
    )
    return InferenceBackendRuntimeStatus(
        backend=_text(
            _safe_attr(candidate, "backend")
            if policy_managed
            else snapshot.get(
                "active_backend",
                _safe_attr(runtime, "active_backend"),
            )
        ),
        device=_text(
            snapshot.get(
                "active_backend_device",
                _safe_attr(runtime, "active_backend_device"),
            )
            or _safe_attr(candidate, "device")
        ),
        model_path=_text(
            snapshot.get(
                "active_model_path",
                _safe_attr(runtime, "active_model_path"),
            )
            or _safe_attr(candidate, "artifact")
        ),
        admission=(
            _text(_safe_attr(candidate, "admission"))
            if policy_managed
            else "unmanaged"
        ),
        acceptance=(
            _text(_safe_attr(candidate, "acceptance"))
            if policy_managed
            else "not_applicable"
        ),
        degraded=degraded,
        policy_managed=policy_managed,
        recovery=_recovery_status(
            runtime,
            policy_managed=policy_managed,
            degraded=degraded,
        ),
        observability=_observability_status(
            runtime,
            policy_managed=policy_managed,
            degraded=degraded,
        ),
    ).to_dict()


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    snapshotter = _safe_attr(runtime, "backend_runtime_snapshot")
    if not callable(snapshotter):
        return {}
    try:
        snapshot = snapshotter()
    except Exception:
        return {}
    return dict(snapshot) if isinstance(snapshot, Mapping) else {}


def _recovery_status(
    runtime: Any,
    *,
    policy_managed: bool,
    degraded: bool,
) -> dict[str, Any]:
    raw_status = _safe_attr(runtime, "backend_recovery_status")
    if not isinstance(raw_status, Mapping):
        state = (
            "unavailable"
            if policy_managed and degraded
            else "not_needed"
            if policy_managed
            else "not_applicable"
        )
        return inactive_recovery_snapshot(enabled=False, state=state)
    return {
        "enabled": bool(raw_status.get("enabled", False)),
        "state": _text(raw_status.get("state")) or "unknown",
        "attempt_count": _non_negative_int(raw_status.get("attempt_count")),
        "consecutive_failures": _non_negative_int(
            raw_status.get("consecutive_failures")
        ),
        "last_attempt_at": _text(raw_status.get("last_attempt_at")),
        "next_attempt_at": _text(raw_status.get("next_attempt_at")),
        "last_error": _text(raw_status.get("last_error")),
        "recovered_at": _text(raw_status.get("recovered_at")),
    }


def _observability_status(
    runtime: Any,
    *,
    policy_managed: bool,
    degraded: bool,
) -> dict[str, Any]:
    raw_status = _safe_attr(runtime, "backend_observability_status")
    if not isinstance(raw_status, Mapping):
        return inactive_backend_observability_snapshot(
            state=(
                "unavailable"
                if policy_managed and degraded
                else "inactive"
                if policy_managed
                else "not_applicable"
            )
        )
    normalized = inactive_backend_observability_snapshot(state="unknown")
    for key in normalized:
        if key in raw_status:
            normalized[key] = raw_status[key]
    normalized["enabled"] = bool(normalized["enabled"])
    normalized["notifications_enabled"] = bool(
        normalized["notifications_enabled"]
    )
    normalized["degraded_duration_sec"] = _non_negative_float(
        normalized["degraded_duration_sec"]
    )
    normalized["degraded_alert_after_sec"] = _non_negative_float(
        normalized["degraded_alert_after_sec"]
    )
    normalized["alert_cooldown_sec"] = _non_negative_float(
        normalized["alert_cooldown_sec"]
    )
    for key in (
        "recovery_failure_threshold",
        "recovery_attempt_count",
        "recovery_consecutive_failures",
        "degradation_count_total",
        "recovery_success_count_total",
        "alert_emitted_count_total",
        "alert_suppressed_count_total",
        "notification_submitted_count_total",
        "notification_failed_count_total",
    ):
        normalized[key] = _non_negative_int(normalized[key])
    return normalized


def _safe_attr(value: Any, name: str) -> Any:
    if value is None:
        return None
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def _text(value: Any) -> str:
    return str(value).strip() if value not in (None, "") else ""


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _non_negative_float(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if parsed < 0.0 or parsed != parsed or parsed == float("inf"):
        return 0.0
    return parsed


__all__ = [
    "InferenceBackendRuntimeStatus",
    "build_backend_runtime_status",
]
