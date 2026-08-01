"""Reporting and acceptance evaluation for backend failover soak tests."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

from yolov8.simulation.backend_failover_soak_config import (
    BackendFailoverSoakSettings,
)
from yolov8.simulation.backend_failover_soak_resources import (
    SoakResourceSnapshot,
)
from yolov8.simulation.backend_failover_soak_traffic import (
    InferenceRequestRecord,
)


_MIB = 1024 * 1024
_STABLE_PHASES = ("baseline", "degraded", "recovered")


@dataclass(frozen=True, slots=True)
class BackendFailoverSoakCheck:
    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SoakPhaseSummary:
    phase: str
    request_count: int
    success_count: int
    failure_count: int
    failure_ratio: float
    p50_latency_ms: float
    p95_latency_ms: float
    maximum_latency_ms: float
    detection_match_ratio: float
    backend_state_match_ratio: float
    backend_counts: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["backend_counts"] = dict(self.backend_counts)
        return payload


@dataclass(frozen=True, slots=True)
class SoakRoundEvidence:
    round_index: int
    degraded_backend: str
    degraded_device: str
    degraded_model_path: str
    degraded_admission: str
    degraded_acceptance: str
    degraded_state: bool
    recovered_backend: str
    recovered_device: str
    recovered_model_path: str
    recovered_admission: str
    recovered_acceptance: str
    recovered_state: bool
    recovery_state: str
    recovery_attempt_count: int
    fault_attempt_count: int
    failover_elapsed_ms: float
    recovery_elapsed_ms: float
    degraded_request_count: int
    recovered_request_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackendFailoverSoakReport:
    passed: bool
    sample_image: str
    expected_emergency_backend: str
    rounds_requested: int
    rounds_completed: int
    warmup: dict[str, Any]
    request_totals: dict[str, Any]
    phase_summaries: tuple[SoakPhaseSummary, ...]
    rounds: tuple[SoakRoundEvidence, ...]
    resources: tuple[SoakResourceSnapshot, ...]
    resource_trend: dict[str, Any]
    fault_injection: dict[str, Any]
    config_integrity: dict[str, Any]
    thresholds: dict[str, Any]
    runtime_overrides: dict[str, Any]
    checks: tuple[BackendFailoverSoakCheck, ...]
    request_errors: tuple[str, ...]
    safety: dict[str, Any]
    elapsed_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": "real_soak",
            "passed": self.passed,
            "sample_image": self.sample_image,
            "expected_emergency_backend": self.expected_emergency_backend,
            "rounds_requested": self.rounds_requested,
            "rounds_completed": self.rounds_completed,
            "warmup": dict(self.warmup),
            "request_totals": dict(self.request_totals),
            "phase_summaries": [item.as_dict() for item in self.phase_summaries],
            "rounds": [item.as_dict() for item in self.rounds],
            "resources": [item.as_dict() for item in self.resources],
            "resource_trend": dict(self.resource_trend),
            "fault_injection": dict(self.fault_injection),
            "config_integrity": dict(self.config_integrity),
            "thresholds": dict(self.thresholds),
            "runtime_overrides": dict(self.runtime_overrides),
            "checks": [item.as_dict() for item in self.checks],
            "request_errors": list(self.request_errors),
            "safety": dict(self.safety),
            "elapsed_ms": self.elapsed_ms,
        }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * float(percentile)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * weight, 3)


def _phase_group(record: InferenceRequestRecord) -> str:
    if record.phase in _STABLE_PHASES:
        return record.phase
    return "transition"


def _state_matches(
    record: InferenceRequestRecord,
    *,
    phase: str,
    emergency_backend: str,
) -> bool:
    if not record.success:
        return False
    if phase == "degraded":
        return (
            record.backend == emergency_backend
            and record.admission == "emergency"
            and record.acceptance == "passed"
            and record.degraded is True
        )
    return (
        record.admission == "production"
        and record.acceptance == "passed"
        and record.degraded is False
    )


def summarize_requests(
    records: Iterable[InferenceRequestRecord],
    *,
    detection_reference: int,
    emergency_backend: str,
) -> tuple[dict[str, Any], tuple[SoakPhaseSummary, ...]]:
    rows = tuple(records)
    grouped = {
        phase: tuple(record for record in rows if _phase_group(record) == phase)
        for phase in (*_STABLE_PHASES, "transition")
    }
    summaries: list[SoakPhaseSummary] = []
    for phase, phase_rows in grouped.items():
        successes = tuple(record for record in phase_rows if record.success)
        failure_count = len(phase_rows) - len(successes)
        detection_matches = sum(
            1
            for record in successes
            if record.detection_count == detection_reference
            and record.image_width > 0
            and record.image_height > 0
        )
        if phase in _STABLE_PHASES:
            state_matches = sum(
                1
                for record in successes
                if _state_matches(
                    record,
                    phase=phase,
                    emergency_backend=emergency_backend,
                )
            )
            state_ratio = state_matches / len(successes) if successes else 0.0
        else:
            state_ratio = 1.0
        backend_counts = Counter(
            f"{record.backend or 'unknown'}/{record.device or 'unknown'}"
            for record in successes
        )
        latencies = [record.latency_ms for record in phase_rows]
        summaries.append(
            SoakPhaseSummary(
                phase=phase,
                request_count=len(phase_rows),
                success_count=len(successes),
                failure_count=failure_count,
                failure_ratio=round(
                    failure_count / len(phase_rows) if phase_rows else 0.0,
                    6,
                ),
                p50_latency_ms=_percentile(latencies, 0.50),
                p95_latency_ms=_percentile(latencies, 0.95),
                maximum_latency_ms=round(max(latencies, default=0.0), 3),
                detection_match_ratio=round(
                    detection_matches / len(successes) if successes else 0.0,
                    6,
                ),
                backend_state_match_ratio=round(state_ratio, 6),
                backend_counts=dict(sorted(backend_counts.items())),
            )
        )

    stable_successes = tuple(
        record
        for record in rows
        if _phase_group(record) in _STABLE_PHASES and record.success
    )
    stable_matches = sum(
        1
        for record in stable_successes
        if record.detection_count == detection_reference
        and record.image_width > 0
        and record.image_height > 0
    )
    failures = sum(1 for record in rows if not record.success)
    totals = {
        "request_count": len(rows),
        "success_count": len(rows) - failures,
        "failure_count": failures,
        "failure_ratio": round(failures / len(rows) if rows else 0.0, 6),
        "stable_detection_match_ratio": round(
            stable_matches / len(stable_successes) if stable_successes else 0.0,
            6,
        ),
    }
    return totals, tuple(summaries)


def build_resource_trend(
    snapshots: tuple[SoakResourceSnapshot, ...],
) -> dict[str, Any]:
    baseline = next(
        (item for item in snapshots if item.label == "baseline_after_warmup"),
        None,
    )
    final = next(
        (item for item in reversed(snapshots) if item.label == "final_recovered"),
        None,
    )
    steady_start = next(
        (item for item in snapshots if item.label.startswith("recovered_round_")),
        None,
    )

    def growth(before: int | None, after: int | None) -> int | None:
        if before is None or after is None:
            return None
        return int(after) - int(before)

    rss_growth = growth(
        baseline.rss_bytes if baseline else None,
        final.rss_bytes if final else None,
    )
    gpu_growth = growth(
        baseline.process_gpu_memory_bytes if baseline else None,
        final.process_gpu_memory_bytes if final else None,
    )
    device_gpu_growth = growth(
        baseline.gpu_memory_used_bytes if baseline else None,
        final.gpu_memory_used_bytes if final else None,
    )
    handle_growth = growth(
        baseline.handle_count if baseline else None,
        final.handle_count if final else None,
    )
    thread_growth = growth(
        baseline.thread_count if baseline else None,
        final.thread_count if final else None,
    )
    steady_rss_growth = growth(
        steady_start.rss_bytes if steady_start else None,
        final.rss_bytes if final else None,
    )
    steady_gpu_growth = growth(
        steady_start.process_gpu_memory_bytes if steady_start else None,
        final.process_gpu_memory_bytes if final else None,
    )
    steady_handle_growth = growth(
        steady_start.handle_count if steady_start else None,
        final.handle_count if final else None,
    )
    steady_thread_growth = growth(
        steady_start.thread_count if steady_start else None,
        final.thread_count if final else None,
    )
    rss_values = [item.rss_bytes for item in snapshots if item.rss_bytes is not None]
    gpu_values = [
        item.process_gpu_memory_bytes
        for item in snapshots
        if item.process_gpu_memory_bytes is not None
    ]
    return {
        "baseline_label": baseline.label if baseline else "",
        "final_label": final.label if final else "",
        "rss_baseline_bytes": baseline.rss_bytes if baseline else None,
        "rss_final_bytes": final.rss_bytes if final else None,
        "rss_growth_bytes": rss_growth,
        "rss_growth_mb": round(rss_growth / _MIB, 3)
        if rss_growth is not None
        else None,
        "rss_positive_growth_mb": (
            round(max(rss_growth, 0) / _MIB, 3) if rss_growth is not None else None
        ),
        "rss_peak_bytes": max(rss_values) if rss_values else None,
        "gpu_process_metric": baseline.process_gpu_metric
        if baseline
        else "unavailable",
        "gpu_process_baseline_bytes": (
            baseline.process_gpu_memory_bytes if baseline else None
        ),
        "gpu_process_final_bytes": final.process_gpu_memory_bytes if final else None,
        "gpu_process_growth_bytes": gpu_growth,
        "gpu_process_growth_mb": (
            round(gpu_growth / _MIB, 3) if gpu_growth is not None else None
        ),
        "gpu_process_positive_growth_mb": (
            round(max(gpu_growth, 0) / _MIB, 3) if gpu_growth is not None else None
        ),
        "gpu_process_peak_bytes": max(gpu_values) if gpu_values else None,
        "gpu_device_growth_bytes": device_gpu_growth,
        "gpu_device_growth_mb": (
            round(device_gpu_growth / _MIB, 3)
            if device_gpu_growth is not None
            else None
        ),
        "handle_baseline": baseline.handle_count if baseline else None,
        "handle_final": final.handle_count if final else None,
        "handle_growth": handle_growth,
        "handle_positive_growth": (
            max(handle_growth, 0) if handle_growth is not None else None
        ),
        "thread_baseline": baseline.thread_count if baseline else None,
        "thread_final": final.thread_count if final else None,
        "thread_growth": thread_growth,
        "thread_positive_growth": (
            max(thread_growth, 0) if thread_growth is not None else None
        ),
        "steady_state_start_label": steady_start.label if steady_start else "",
        "steady_state_rss_growth_mb": (
            round(steady_rss_growth / _MIB, 3)
            if steady_rss_growth is not None
            else None
        ),
        "steady_state_rss_positive_growth_mb": (
            round(max(steady_rss_growth, 0) / _MIB, 3)
            if steady_rss_growth is not None
            else None
        ),
        "steady_state_gpu_process_growth_mb": (
            round(steady_gpu_growth / _MIB, 3)
            if steady_gpu_growth is not None
            else None
        ),
        "steady_state_gpu_process_positive_growth_mb": (
            round(max(steady_gpu_growth, 0) / _MIB, 3)
            if steady_gpu_growth is not None
            else None
        ),
        "steady_state_handle_growth": steady_handle_growth,
        "steady_state_handle_positive_growth": (
            max(steady_handle_growth, 0)
            if steady_handle_growth is not None
            else None
        ),
        "steady_state_thread_growth": steady_thread_growth,
        "steady_state_thread_positive_growth": (
            max(steady_thread_growth, 0)
            if steady_thread_growth is not None
            else None
        ),
    }


def build_soak_checks(
    *,
    settings: BackendFailoverSoakSettings,
    expected_emergency_backend: str,
    warmup: dict[str, Any],
    request_totals: dict[str, Any],
    phase_summaries: tuple[SoakPhaseSummary, ...],
    rounds: tuple[SoakRoundEvidence, ...],
    resource_trend: dict[str, Any],
    fault_attempt_count: int,
    config_unchanged: bool,
    cleanup_errors: tuple[str, ...],
    notifications_disabled: bool,
) -> tuple[BackendFailoverSoakCheck, ...]:
    phases = {summary.phase: summary for summary in phase_summaries}
    volume_ready = phases[
        "baseline"
    ].request_count >= settings.requests_per_phase and all(
        item.degraded_request_count >= settings.requests_per_phase
        and item.recovered_request_count >= settings.requests_per_phase
        for item in rounds
    )
    stable_p95 = max(phases[phase].p95_latency_ms for phase in _STABLE_PHASES)
    transition_latency = max(
        [phases["transition"].maximum_latency_ms]
        + [item.failover_elapsed_ms for item in rounds]
        + [item.recovery_elapsed_ms for item in rounds]
    )
    rss_growth = resource_trend.get("rss_positive_growth_mb")
    gpu_growth = resource_trend.get("gpu_process_positive_growth_mb")
    gpu_observed = gpu_growth is not None
    gpu_passed = (
        gpu_observed and gpu_growth <= settings.maximum_gpu_memory_growth_mb
        if settings.require_gpu_telemetry
        else not gpu_observed or gpu_growth <= settings.maximum_gpu_memory_growth_mb
    )
    phase_state_match = all(
        phases[phase].backend_state_match_ratio == 1.0 for phase in _STABLE_PHASES
    )
    emergency_selected = len(rounds) == settings.rounds and all(
        item.degraded_backend == expected_emergency_backend
        and item.degraded_admission == "emergency"
        and item.degraded_acceptance == "passed"
        and item.degraded_state is True
        for item in rounds
    )
    production_recovered = len(rounds) == settings.rounds and all(
        item.recovered_admission == "production"
        and item.recovered_acceptance == "passed"
        and item.recovered_state is False
        and item.recovery_state == "recovered"
        and item.recovery_attempt_count >= 1
        for item in rounds
    )
    transitions_are_real = len(rounds) == settings.rounds and all(
        item.degraded_model_path != item.recovered_model_path for item in rounds
    )
    return (
        BackendFailoverSoakCheck(
            "production_warmup",
            bool(
                warmup.get("production_ready") and warmup.get("detections_consistent")
            ),
            f"requests={warmup.get('request_count')}, detections={warmup.get('detection_counts')}",
        ),
        BackendFailoverSoakCheck(
            "rounds_completed",
            len(rounds) == settings.rounds,
            f"completed={len(rounds)}, requested={settings.rounds}",
        ),
        BackendFailoverSoakCheck(
            "continuous_request_volume",
            volume_ready,
            f"baseline={phases['baseline'].request_count}, per_phase_target={settings.requests_per_phase}",
        ),
        BackendFailoverSoakCheck(
            "request_reliability",
            request_totals["failure_ratio"] <= settings.maximum_request_failure_ratio,
            f"failure_ratio={request_totals['failure_ratio']}, limit={settings.maximum_request_failure_ratio}",
        ),
        BackendFailoverSoakCheck(
            "detection_consistency",
            request_totals["stable_detection_match_ratio"]
            >= settings.minimum_detection_match_ratio,
            f"match_ratio={request_totals['stable_detection_match_ratio']}, minimum={settings.minimum_detection_match_ratio}",
        ),
        BackendFailoverSoakCheck(
            "backend_phase_consistency",
            phase_state_match,
            ", ".join(
                f"{phase}={phases[phase].backend_state_match_ratio}"
                for phase in _STABLE_PHASES
            ),
        ),
        BackendFailoverSoakCheck(
            "repeated_fault_injection",
            len(rounds) == settings.rounds
            and fault_attempt_count >= settings.rounds
            and all(item.fault_attempt_count >= 1 for item in rounds),
            f"attempts={fault_attempt_count}, rounds={settings.rounds}",
        ),
        BackendFailoverSoakCheck(
            "accepted_emergency_each_round",
            emergency_selected,
            f"expected={expected_emergency_backend}, observed={[item.degraded_backend for item in rounds]}",
        ),
        BackendFailoverSoakCheck(
            "automatic_recovery_each_round",
            production_recovered,
            f"states={[item.recovery_state for item in rounds]}",
        ),
        BackendFailoverSoakCheck(
            "real_model_transitions",
            transitions_are_real,
            f"completed_transitions={sum(item.degraded_model_path != item.recovered_model_path for item in rounds)}",
        ),
        BackendFailoverSoakCheck(
            "steady_state_latency",
            stable_p95 <= settings.maximum_p95_latency_ms,
            f"maximum_p95_ms={stable_p95}, limit_ms={settings.maximum_p95_latency_ms}",
        ),
        BackendFailoverSoakCheck(
            "transition_latency",
            transition_latency <= settings.maximum_transition_latency_ms,
            f"maximum_ms={round(transition_latency, 3)}, limit_ms={settings.maximum_transition_latency_ms}",
        ),
        BackendFailoverSoakCheck(
            "rss_growth",
            rss_growth is not None and rss_growth <= settings.maximum_rss_growth_mb,
            f"growth_mb={rss_growth}, limit_mb={settings.maximum_rss_growth_mb}",
        ),
        BackendFailoverSoakCheck(
            "gpu_memory_growth",
            gpu_passed,
            f"observed={gpu_observed}, growth_mb={gpu_growth}, limit_mb={settings.maximum_gpu_memory_growth_mb}",
        ),
        BackendFailoverSoakCheck(
            "local_notifications_only",
            notifications_disabled,
            f"external_notifications_disabled={notifications_disabled}",
        ),
        BackendFailoverSoakCheck(
            "formal_config_unchanged",
            config_unchanged,
            f"source config checksum unchanged={config_unchanged}",
        ),
        BackendFailoverSoakCheck(
            "resource_cleanup",
            not cleanup_errors,
            "ok" if not cleanup_errors else "; ".join(cleanup_errors),
        ),
    )


__all__ = [
    "BackendFailoverSoakCheck",
    "BackendFailoverSoakReport",
    "SoakPhaseSummary",
    "SoakRoundEvidence",
    "build_resource_trend",
    "build_soak_checks",
    "summarize_requests",
]
