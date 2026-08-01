"""Aggregation helpers for inference-backend observability metrics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


_COUNTER_KEYS = (
    "degradation_count_total",
    "recovery_success_count_total",
    "alert_emitted_count_total",
    "alert_suppressed_count_total",
    "notification_submitted_count_total",
    "notification_failed_count_total",
)


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(int(value), 0)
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


def build_backend_metrics_summary(
    statuses: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate bounded-cardinality metrics from engine runtime snapshots."""

    rows = [dict(status) for status in statuses]
    summary: dict[str, Any] = {
        "engine_count": len(rows),
        "degraded_engine_count": 0,
        "active_incident_count": 0,
        "recovery_attempt_count": 0,
        "recovery_consecutive_failure_count": 0,
        "degraded_duration_sec_max": 0.0,
    }
    summary.update({key: 0 for key in _COUNTER_KEYS})

    for status in rows:
        if bool(status.get("degraded", False)):
            summary["degraded_engine_count"] += 1
        recovery = status.get("recovery")
        recovery_status = recovery if isinstance(recovery, Mapping) else {}
        summary["recovery_attempt_count"] += _non_negative_int(recovery_status.get("attempt_count"))
        summary["recovery_consecutive_failure_count"] += _non_negative_int(recovery_status.get("consecutive_failures"))
        observability = status.get("observability")
        metrics = observability if isinstance(observability, Mapping) else {}
        if str(metrics.get("incident_id") or "").strip():
            summary["active_incident_count"] += 1
        summary["degraded_duration_sec_max"] = max(
            summary["degraded_duration_sec_max"],
            _non_negative_float(metrics.get("degraded_duration_sec")),
        )
        for key in _COUNTER_KEYS:
            summary[key] += _non_negative_int(metrics.get(key))

    summary["inference_degraded"] = summary["degraded_engine_count"] > 0
    summary["degraded_duration_sec_max"] = round(
        summary["degraded_duration_sec_max"],
        3,
    )
    return summary


__all__ = ["build_backend_metrics_summary"]
