"""Runtime Guard notification retry selection and alert analytics."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

from yolov8.utils.runtime_guard_alert_policy import (
    RuntimeGuardNotificationRetryPolicy,
)


def _parse_datetime(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _duration_minutes(start: object, end: object) -> float | None:
    start_at = _parse_datetime(start)
    end_at = _parse_datetime(end)
    if start_at is None or end_at is None or end_at < start_at:
        return None
    return (end_at - start_at).total_seconds() / 60.0


def _average(values: Iterable[float]) -> float | None:
    numbers = list(values)
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _non_negative_metric(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def build_runtime_guard_alert_summary(
    events: Iterable[object],
    policy: RuntimeGuardNotificationRetryPolicy,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build lifecycle and notification KPIs for persisted alert events."""
    rows = list(events)
    now_at = now or datetime.now()
    recent_cutoff = now_at - timedelta(minutes=policy.health_window_minutes)
    pending = 0
    processing = 0
    recovered = 0
    acknowledged = 0
    submitted = 0
    pending_delivery = 0
    partial_failure = 0
    sent = 0
    exhausted = 0
    dead_letter = 0
    requeued = 0
    recent_rows: list[object] = []
    acknowledged_minutes: list[float] = []
    recovered_minutes: list[float] = []

    for event in rows:
        status = str(getattr(event, "status", "待确认") or "待确认")
        if status == "已恢复":
            recovered += 1
        elif status == "处理中":
            processing += 1
        else:
            pending += 1

        notification_sent = bool(getattr(event, "notification_sent", False))
        notification_pending = bool(getattr(event, "notification_pending", False))
        dispatch_accepted = bool(
            getattr(event, "notification_dispatch_accepted", False)
            or notification_sent
        )
        channel_results = dict(
            getattr(event, "notification_channel_results", {}) or {}
        )
        channel_attempts = dict(
            getattr(event, "notification_channel_attempts", {}) or {}
        )
        attempts = int(getattr(event, "notification_attempt_count", 0) or 0)
        if dispatch_accepted:
            submitted += 1
        if notification_pending:
            pending_delivery += 1
        if notification_sent:
            sent += 1
        if bool(getattr(event, "notification_dead_letter", False)):
            dead_letter += 1
        requeued += int(getattr(event, "notification_requeue_count", 0) or 0)
        channel_values = [value for value in channel_results.values() if value is not None]
        failed_channels = [
            name for name, value in channel_results.items() if value is False
        ]
        if any(value is True for value in channel_values) and failed_channels:
            partial_failure += 1
        if failed_channels:
            if all(
                int(channel_attempts.get(name, attempts) or 0) >= policy.max_attempts
                for name in failed_channels
            ):
                exhausted += 1
        elif not notification_pending and not notification_sent and attempts >= policy.max_attempts:
            exhausted += 1

        created_at = _parse_datetime(getattr(event, "created_at", ""))
        if created_at is not None and created_at >= recent_cutoff:
            recent_rows.append(event)

        acknowledged_duration = _duration_minutes(
            getattr(event, "created_at", ""),
            getattr(event, "acknowledged_at", ""),
        )
        if acknowledged_duration is not None:
            acknowledged += 1
            acknowledged_minutes.append(acknowledged_duration)
        recovered_duration = _duration_minutes(
            getattr(event, "created_at", ""),
            getattr(event, "recovered_at", ""),
        )
        if recovered_duration is not None:
            recovered_minutes.append(recovered_duration)

    total = len(rows)
    failed = max(total - sent - pending_delivery, 0)
    recent_failed = sum(
        not bool(getattr(event, "notification_sent", False))
        and not bool(getattr(event, "notification_pending", False))
        for event in recent_rows
    )
    recent_total = len(recent_rows)
    recent_failure_rate = recent_failed / recent_total if recent_total else 0.0
    if total == 0:
        health_status = "no_data"
    elif dead_letter or exhausted:
        health_status = "critical"
    elif pending_delivery and not failed:
        health_status = "pending"
    elif (
        recent_failed > 0
        and recent_total >= policy.health_min_samples
        and recent_failure_rate >= policy.health_failure_rate_warning
    ):
        health_status = "warning"
    elif failed:
        health_status = "warning"
    else:
        health_status = "healthy"

    submission_rate = round(submitted * 100.0 / total, 1) if total else 0.0
    delivery_rate = round(sent * 100.0 / total, 1) if total else 0.0
    return {
        "total_count": total,
        "pending_count": pending,
        "processing_count": processing,
        "recovered_count": recovered,
        "notification_sent_count": sent,
        "notification_failed_count": failed,
        "notification_pending_count": pending_delivery,
        "notification_partial_failure_count": partial_failure,
        "notification_exhausted_count": exhausted,
        "notification_dead_letter_count": dead_letter,
        "notification_requeue_count": requeued,
        "notification_submission_rate_pct": submission_rate,
        "notification_delivery_rate_pct": delivery_rate,
        "acknowledged_count": acknowledged,
        "acknowledgement_rate_pct": (
            round(acknowledged * 100.0 / total, 1) if total else 0.0
        ),
        "recovery_rate_pct": round(recovered * 100.0 / total, 1) if total else 0.0,
        "average_acknowledge_minutes": (
            None
            if not acknowledged_minutes
            else round(float(_average(acknowledged_minutes) or 0.0), 1)
        ),
        "average_recovery_minutes": (
            None
            if not recovered_minutes
            else round(float(_average(recovered_minutes) or 0.0), 1)
        ),
        "recent_count": recent_total,
        "recent_notification_failed_count": recent_failed,
        "recent_notification_failure_rate_pct": round(recent_failure_rate * 100.0, 1),
        "health_window_minutes": policy.health_window_minutes,
        "health_status": health_status,
    }


def build_runtime_guard_delivery_summary(
    records: Iterable[object],
    *,
    sla_ms: float,
) -> dict[str, Any]:
    """Build delivery latency, SLA, status, and per-channel success metrics."""
    rows = list(records)
    normalized_sla_ms = _non_negative_metric(sla_ms) or 0.0
    latencies = sorted(
        _non_negative_metric(getattr(record, "latency_ms", 0.0)) or 0.0
        for record in rows
    )
    status_counts = {
        "success": 0,
        "partial": 0,
        "failed": 0,
        "dead_letter": 0,
    }
    channel_totals: dict[str, int] = {}
    channel_successes: dict[str, int] = {}
    channel_latencies: dict[str, list[float]] = {}
    for record in rows:
        status = str(getattr(record, "status", "failed") or "failed")
        status_counts[status if status in status_counts else "failed"] += 1
        for channel, result in dict(
            getattr(record, "channel_results", {}) or {}
        ).items():
            if result is None:
                continue
            name = str(channel)
            channel_totals[name] = channel_totals.get(name, 0) + 1
            if result is True:
                channel_successes[name] = channel_successes.get(name, 0) + 1
        for channel, latency in dict(
            getattr(record, "channel_latency_ms", {}) or {}
        ).items():
            normalized_latency = _non_negative_metric(latency)
            if normalized_latency is None:
                continue
            channel_latencies.setdefault(str(channel), []).append(normalized_latency)
    total = len(rows)
    breached = sum(
        bool(getattr(record, "sla_breached", False)) for record in rows
    )
    p95_latency = 0.0
    if latencies:
        p95_index = max(math.ceil(len(latencies) * 0.95) - 1, 0)
        p95_latency = latencies[p95_index]
    return {
        "delivery_attempt_count": total,
        "delivery_success_count": status_counts["success"],
        "delivery_partial_count": status_counts["partial"],
        "delivery_failed_count": status_counts["failed"],
        "delivery_dead_letter_count": status_counts["dead_letter"],
        "delivery_average_latency_ms": (
            round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        ),
        "delivery_p95_latency_ms": round(p95_latency, 1),
        "delivery_sla_ms": normalized_sla_ms,
        "delivery_sla_breach_count": breached,
        "delivery_sla_breach_rate_pct": (
            round(breached * 100.0 / total, 1) if total else 0.0
        ),
        "delivery_channel_success_rate_pct": {
            channel: round(
                channel_successes.get(channel, 0) * 100.0 / count,
                1,
            )
            for channel, count in channel_totals.items()
        },
        "delivery_channel_latency": {
            channel: {
                "sample_count": len(values),
                "average_latency_ms": round(sum(values) / len(values), 1),
                "p95_latency_ms": round(
                    sorted(values)[max(math.ceil(len(values) * 0.95) - 1, 0)],
                    1,
                ),
                "sla_breach_count": sum(
                    value > normalized_sla_ms for value in values
                ),
                "sla_breach_rate_pct": round(
                    sum(value > normalized_sla_ms for value in values)
                    * 100.0
                    / len(values),
                    1,
                ),
            }
            for channel, values in channel_latencies.items()
        },
    }


def select_runtime_guard_notification_retry_candidates(
    events: Iterable[object],
    policy: RuntimeGuardNotificationRetryPolicy,
    *,
    now: datetime | None = None,
    readiness: Mapping[str, bool | None] | None = None,
) -> list[object]:
    """Select active failed notifications whose cooldown has elapsed."""
    now_at = now or datetime.now()
    candidates: list[object] = []
    for event in events:
        if bool(getattr(event, "notification_sent", False)):
            continue
        if bool(getattr(event, "notification_pending", False)):
            continue
        if str(getattr(event, "status", "待确认") or "待确认") == "已恢复":
            continue
        attempts = int(getattr(event, "notification_attempt_count", 0) or 0)
        channel_results = dict(
            getattr(event, "notification_channel_results", {}) or {}
        )
        channel_attempts = dict(
            getattr(event, "notification_channel_attempts", {}) or {}
        )
        failed_channels = [
            name for name, value in channel_results.items() if value is False
        ]
        if failed_channels:
            if not any(
                int(channel_attempts.get(name, attempts) or 0) < policy.max_attempts
                for name in failed_channels
            ):
                continue
        elif attempts >= policy.max_attempts:
            continue
        last_attempt = _parse_datetime(
            getattr(event, "last_notification_attempt_at", "")
        )
        if last_attempt is not None:
            elapsed = (now_at - last_attempt).total_seconds()
            if elapsed < policy.cooldown_sec:
                continue
        if readiness is not None and not select_runtime_guard_retry_channels(
            event,
            policy,
            readiness,
        ):
            continue
        candidates.append(event)

    severity_order = {"高": 0, "中": 1, "低": 2}
    candidates.sort(
        key=lambda event: (
            severity_order.get(str(getattr(event, "severity", "")), 3),
            str(getattr(event, "last_notification_attempt_at", "") or ""),
            str(getattr(event, "created_at", "") or ""),
        )
    )
    return candidates[: policy.auto_retry_batch_size]


def select_runtime_guard_retry_channels(
    event: object,
    policy: RuntimeGuardNotificationRetryPolicy,
    readiness: Mapping[str, bool | None],
) -> tuple[str, ...]:
    """Select failed, ready channels that have attempts remaining."""
    channel_results = dict(
        getattr(event, "notification_channel_results", {}) or {}
    )
    channel_attempts = dict(
        getattr(event, "notification_channel_attempts", {}) or {}
    )
    legacy_attempts = int(
        getattr(event, "notification_attempt_count", 0) or 0
    )
    failed_channels = [
        name for name, value in channel_results.items() if value is False
    ]
    if not failed_channels and not bool(getattr(event, "notification_sent", False)):
        failed_channels = [
            str(name) for name, value in readiness.items() if value is True
        ]
    return tuple(
        name
        for name in failed_channels
        if readiness.get(name) is True
        and int(channel_attempts.get(name, legacy_attempts) or 0)
        < policy.max_attempts
    )


def build_runtime_guard_notification_health(
    channel_results: Mapping[str, bool | None],
    *,
    checked_at: datetime | None = None,
    error: str = "",
) -> dict[str, Any]:
    """Normalize channel probe results into one UI-friendly health snapshot."""
    checked = checked_at or datetime.now()
    channels = {
        str(name): value if value is None else bool(value)
        for name, value in channel_results.items()
    }
    enabled_count = sum(value is not None for value in channels.values())
    healthy_count = sum(value is True for value in channels.values())
    failed_count = sum(value is False for value in channels.values())
    if error:
        status = "error"
    elif enabled_count == 0:
        status = "disabled"
    elif failed_count:
        status = "degraded"
    else:
        status = "healthy"
    return {
        "checked_at": checked.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "channels": channels,
        "enabled_count": enabled_count,
        "healthy_count": healthy_count,
        "failed_count": failed_count,
        "error": str(error or ""),
    }


__all__ = [
    "build_runtime_guard_alert_summary",
    "build_runtime_guard_delivery_summary",
    "build_runtime_guard_notification_health",
    "select_runtime_guard_notification_retry_candidates",
    "select_runtime_guard_retry_channels",
]
