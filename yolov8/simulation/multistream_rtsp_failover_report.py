"""Evidence model and acceptance checks for multi-stream RTSP isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.multistream_rtsp_failover_config import (
    MultiStreamRTSPFailoverSettings,
)
from yolov8.simulation.video_backend_failover_report import VideoFailoverCheck


@dataclass(frozen=True, slots=True)
class MultiStreamPhaseEvidence:
    phase: str
    result_counts: dict[str, int]
    session_ids: dict[str, str]
    maximum_batch_latency_ms: float
    backend_status: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MultiStreamOutageEvidence:
    cycle_index: int
    target_camera_id: int
    disconnect_detection_ms: float
    publisher_offline_ms: float
    reconnect_elapsed_ms: float
    target_reconnect_count_before: int
    target_reconnect_count_after: int
    target_session_before: str
    target_session_after: str
    target_results_during_outage: int
    unaffected_result_counts: dict[str, int]
    unaffected_reconnect_deltas: dict[str, int]
    unaffected_sessions_before: dict[str, str]
    unaffected_sessions_after: dict[str, str]
    unaffected_maximum_gap_ms: dict[str, float]
    maximum_batch_latency_ms: float
    manager_reconnecting_seen: bool
    emergency_maintained: bool
    publisher_pid_before: int
    publisher_pid_after: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MultiStreamRTSPFailoverReport:
    passed: bool
    sources: tuple[str, ...]
    expected_emergency_backend: str
    stream_count: int
    target_stream_index: int
    cycles_requested: int
    cycles_completed: int
    failover_elapsed_ms: float
    recovery_elapsed_ms: float
    startup_stability: dict[str, Any]
    baseline: MultiStreamPhaseEvidence
    degraded: MultiStreamPhaseEvidence
    recovered: MultiStreamPhaseEvidence
    cycles: tuple[MultiStreamOutageEvidence, ...]
    continuity: dict[str, Any]
    resources: tuple[SoakResourceSnapshot, ...]
    resource_trend: dict[str, Any]
    final_stream_status: tuple[dict[str, Any], ...]
    fixture: dict[str, Any]
    fault_injection: dict[str, Any]
    config_integrity: dict[str, Any]
    thresholds: dict[str, Any]
    runtime_overrides: dict[str, Any]
    checks: tuple[VideoFailoverCheck, ...]
    runtime_errors: tuple[str, ...]
    backend_status_history: tuple[dict[str, Any], ...]
    safety: dict[str, Any]
    elapsed_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": "real_multistream_rtsp_backend_soak",
            "passed": self.passed,
            "sources": list(self.sources),
            "expected_emergency_backend": self.expected_emergency_backend,
            "stream_count": self.stream_count,
            "target_stream_index": self.target_stream_index,
            "cycles_requested": self.cycles_requested,
            "cycles_completed": self.cycles_completed,
            "failover_elapsed_ms": self.failover_elapsed_ms,
            "recovery_elapsed_ms": self.recovery_elapsed_ms,
            "startup_stability": dict(self.startup_stability),
            "baseline": self.baseline.as_dict(),
            "degraded": self.degraded.as_dict(),
            "recovered": self.recovered.as_dict(),
            "cycles": [item.as_dict() for item in self.cycles],
            "continuity": dict(self.continuity),
            "resources": [item.as_dict() for item in self.resources],
            "resource_trend": dict(self.resource_trend),
            "final_stream_status": [dict(item) for item in self.final_stream_status],
            "fixture": dict(self.fixture),
            "fault_injection": dict(self.fault_injection),
            "config_integrity": dict(self.config_integrity),
            "thresholds": dict(self.thresholds),
            "runtime_overrides": dict(self.runtime_overrides),
            "checks": [item.as_dict() for item in self.checks],
            "runtime_errors": list(self.runtime_errors),
            "backend_status_history": [
                dict(item) for item in self.backend_status_history
            ],
            "safety": dict(self.safety),
            "elapsed_ms": self.elapsed_ms,
        }


def build_multistream_rtsp_checks(
    *,
    settings: MultiStreamRTSPFailoverSettings,
    expected_emergency_backend: str,
    baseline: MultiStreamPhaseEvidence,
    degraded: MultiStreamPhaseEvidence,
    recovered: MultiStreamPhaseEvidence,
    cycles: tuple[MultiStreamOutageEvidence, ...],
    continuity: dict[str, Any],
    resource_trend: dict[str, Any],
    failover_elapsed_ms: float,
    recovery_elapsed_ms: float,
    startup_stability: dict[str, Any],
    fault_attempt_count: int,
    runtime_errors: tuple[str, ...],
    config_unchanged: bool,
    notifications_disabled: bool,
    loopback_only: bool,
    detector_cleaned: bool,
    manager_cleaned: bool,
    engine_cleaned: bool,
    capture_children_cleaned: bool,
    fixture_children_cleaned: bool,
    temporary_artifacts_cleaned: bool,
) -> tuple[VideoFailoverCheck, ...]:
    """Build explicit pass/fail gates from collected multi-stream evidence."""

    camera_keys = {str(index) for index in range(settings.stream_count)}
    unaffected_keys = camera_keys - {str(settings.target_stream_index)}
    cycles_complete = len(cycles) == settings.outage_cycles

    def phase_ready(phase: MultiStreamPhaseEvidence, minimum: int) -> bool:
        return camera_keys == set(phase.result_counts) and all(
            phase.result_counts[key] >= minimum for key in camera_keys
        )

    baseline_status = baseline.backend_status
    degraded_status = degraded.backend_status
    recovered_status = recovered.backend_status
    unaffected_progress = cycles_complete and all(
        unaffected_keys == set(cycle.unaffected_result_counts)
        and all(
            cycle.unaffected_result_counts[key]
            >= settings.minimum_unaffected_results_during_outage
            for key in unaffected_keys
        )
        for cycle in cycles
    )
    unaffected_isolated = cycles_complete and all(
        all(cycle.unaffected_reconnect_deltas.get(key) == 0 for key in unaffected_keys)
        and all(
            cycle.unaffected_sessions_before.get(key)
            == cycle.unaffected_sessions_after.get(key)
            != ""
            for key in unaffected_keys
        )
        for cycle in cycles
    )
    gaps_bounded = cycles_complete and all(
        all(
            gap <= settings.maximum_unaffected_result_gap_ms
            for gap in cycle.unaffected_maximum_gap_ms.values()
        )
        for cycle in cycles
    )
    target_reconnected = cycles_complete and all(
        cycle.manager_reconnecting_seen
        and cycle.target_reconnect_count_after > cycle.target_reconnect_count_before
        and cycle.target_session_before
        and cycle.target_session_after
        and cycle.target_session_before != cycle.target_session_after
        for cycle in cycles
    )
    emergency_held = cycles_complete and all(
        cycle.emergency_maintained for cycle in cycles
    )
    maximum_disconnect_ms = max(
        (cycle.disconnect_detection_ms for cycle in cycles), default=0.0
    )
    maximum_reconnect_ms = max(
        (cycle.reconnect_elapsed_ms for cycle in cycles), default=0.0
    )
    all_batch_latencies = (
        baseline.maximum_batch_latency_ms,
        degraded.maximum_batch_latency_ms,
        recovered.maximum_batch_latency_ms,
        *(cycle.maximum_batch_latency_ms for cycle in cycles),
    )
    maximum_batch_latency = max(all_batch_latencies, default=0.0)
    video = settings.rtsp.video

    def resource_value(name: str) -> Any:
        return resource_trend.get(name)

    gpu_growth = resource_value("gpu_process_positive_growth_mb")
    steady_gpu_growth = resource_value(
        "steady_state_gpu_process_positive_growth_mb"
    )
    gpu_growth_ok = (
        gpu_growth is not None and gpu_growth <= video.maximum_gpu_memory_growth_mb
        if video.require_gpu_telemetry
        else gpu_growth is None or gpu_growth <= video.maximum_gpu_memory_growth_mb
    )
    steady_gpu_ok = (
        steady_gpu_growth is not None
        and steady_gpu_growth <= video.maximum_steady_state_gpu_memory_growth_mb
        if video.require_gpu_telemetry
        else steady_gpu_growth is None
        or steady_gpu_growth <= video.maximum_steady_state_gpu_memory_growth_mb
    )

    return (
        VideoFailoverCheck(
            "stable_multistream_baseline_established",
            bool(startup_stability.get("stable"))
            and float(startup_stability.get("stable_duration_sec", 0.0))
            >= settings.stability_window_sec
            and len(startup_stability.get("session_ids", {}))
            == settings.stream_count,
            (
                f"stable_duration_sec={startup_stability.get('stable_duration_sec')}, "
                f"startup_reconnect_counts={startup_stability.get('reconnect_counts')}"
            ),
        ),
        VideoFailoverCheck(
            "baseline_all_streams_production",
            phase_ready(baseline, settings.baseline_results_per_stream)
            and baseline_status.get("admission") == "production"
            and baseline_status.get("acceptance") == "passed"
            and baseline_status.get("degraded") is False,
            f"counts={baseline.result_counts}, backend={baseline_status.get('backend')}",
        ),
        VideoFailoverCheck(
            "accepted_emergency_all_streams",
            phase_ready(degraded, settings.degraded_results_per_stream)
            and degraded_status.get("backend") == expected_emergency_backend
            and degraded_status.get("admission") == "emergency"
            and degraded_status.get("acceptance") == "passed"
            and degraded_status.get("degraded") is True
            and fault_attempt_count >= 1,
            f"counts={degraded.result_counts}, backend={degraded_status.get('backend')}",
        ),
        VideoFailoverCheck(
            "backend_transition_preserves_stream_sessions",
            baseline.session_ids == degraded.session_ids
            and all(baseline.session_ids.get(key) for key in camera_keys),
            (
                f"baseline={baseline.session_ids}, "
                f"degraded={degraded.session_ids}"
            ),
        ),
        VideoFailoverCheck(
            "outage_cycles_completed",
            cycles_complete,
            f"completed={len(cycles)}/{settings.outage_cycles}",
        ),
        VideoFailoverCheck(
            "unaffected_streams_continue_inference",
            unaffected_progress,
            f"counts={[cycle.unaffected_result_counts for cycle in cycles]}",
        ),
        VideoFailoverCheck(
            "unaffected_streams_do_not_reconnect",
            unaffected_isolated,
            (
                "reconnect_deltas="
                f"{[cycle.unaffected_reconnect_deltas for cycle in cycles]}"
            ),
        ),
        VideoFailoverCheck(
            "target_stream_reconnects_with_new_session",
            target_reconnected,
            (
                "target_sessions="
                f"{[(cycle.target_session_before, cycle.target_session_after) for cycle in cycles]}"
            ),
        ),
        VideoFailoverCheck(
            "emergency_backend_maintained_during_outages",
            emergency_held,
            f"maintained={[cycle.emergency_maintained for cycle in cycles]}",
        ),
        VideoFailoverCheck(
            "bounded_unaffected_result_gap",
            gaps_bounded,
            (
                f"gaps_ms={[cycle.unaffected_maximum_gap_ms for cycle in cycles]}, "
                f"limit_ms={settings.maximum_unaffected_result_gap_ms}"
            ),
        ),
        VideoFailoverCheck(
            "bounded_batch_latency",
            maximum_batch_latency <= settings.maximum_batch_latency_ms,
            f"maximum_ms={maximum_batch_latency}, limit_ms={settings.maximum_batch_latency_ms}",
        ),
        VideoFailoverCheck(
            "bounded_fault_transition_latency",
            max(failover_elapsed_ms, recovery_elapsed_ms)
            <= video.maximum_transition_latency_ms,
            (
                f"failover_ms={failover_elapsed_ms}, recovery_ms={recovery_elapsed_ms}, "
                f"limit_ms={video.maximum_transition_latency_ms}"
            ),
        ),
        VideoFailoverCheck(
            "bounded_disconnect_detection",
            maximum_disconnect_ms <= settings.rtsp.maximum_disconnect_detection_ms,
            f"maximum_ms={maximum_disconnect_ms}",
        ),
        VideoFailoverCheck(
            "bounded_target_reconnect",
            maximum_reconnect_ms <= settings.rtsp.maximum_reconnect_latency_ms,
            f"maximum_ms={maximum_reconnect_ms}",
        ),
        VideoFailoverCheck(
            "automatic_backend_recovery_all_streams",
            phase_ready(recovered, settings.recovered_results_per_stream)
            and recovered_status.get("admission") == "production"
            and recovered_status.get("acceptance") == "passed"
            and recovered_status.get("degraded") is False
            and recovered_status.get("recovery", {}).get("state") == "recovered",
            f"counts={recovered.result_counts}, state={recovered_status.get('recovery', {}).get('state')}",
        ),
        VideoFailoverCheck(
            "per_session_source_frame_continuity",
            continuity.get("source_frame_regressions") == 0,
            f"regressions={continuity.get('source_frame_regressions')}",
        ),
        VideoFailoverCheck(
            "runtime_reliability",
            not runtime_errors,
            "ok" if not runtime_errors else "; ".join(runtime_errors),
        ),
        VideoFailoverCheck(
            "rss_growth",
            resource_value("rss_positive_growth_mb") is not None
            and resource_value("rss_positive_growth_mb")
            <= video.maximum_rss_growth_mb,
            f"growth_mb={resource_value('rss_positive_growth_mb')}",
        ),
        VideoFailoverCheck(
            "gpu_memory_growth",
            gpu_growth_ok,
            f"growth_mb={gpu_growth}",
        ),
        VideoFailoverCheck(
            "handle_runtime_footprint",
            resource_value("handle_positive_growth") is not None
            and resource_value("handle_positive_growth")
            <= video.maximum_handle_growth,
            f"growth={resource_value('handle_positive_growth')}",
        ),
        VideoFailoverCheck(
            "thread_runtime_footprint",
            resource_value("thread_positive_growth") is not None
            and resource_value("thread_positive_growth")
            <= video.maximum_thread_growth,
            f"growth={resource_value('thread_positive_growth')}",
        ),
        VideoFailoverCheck(
            "steady_state_rss_growth",
            resource_value("steady_state_rss_positive_growth_mb") is not None
            and resource_value("steady_state_rss_positive_growth_mb")
            <= video.maximum_steady_state_rss_growth_mb,
            f"growth_mb={resource_value('steady_state_rss_positive_growth_mb')}",
        ),
        VideoFailoverCheck(
            "steady_state_gpu_memory_growth",
            steady_gpu_ok,
            f"growth_mb={steady_gpu_growth}",
        ),
        VideoFailoverCheck(
            "steady_state_handle_growth",
            resource_value("steady_state_handle_positive_growth") is not None
            and resource_value("steady_state_handle_positive_growth")
            <= video.maximum_steady_state_handle_growth,
            f"growth={resource_value('steady_state_handle_positive_growth')}",
        ),
        VideoFailoverCheck(
            "steady_state_thread_growth",
            resource_value("steady_state_thread_positive_growth") is not None
            and resource_value("steady_state_thread_positive_growth")
            <= video.maximum_steady_state_thread_growth,
            f"growth={resource_value('steady_state_thread_positive_growth')}",
        ),
        VideoFailoverCheck(
            "loopback_only_and_notifications_disabled",
            loopback_only
            and notifications_disabled
            and not video.runtime_integrations_enabled,
            f"loopback_only={loopback_only}, notifications_disabled={notifications_disabled}",
        ),
        VideoFailoverCheck(
            "formal_config_unchanged",
            config_unchanged,
            f"source config checksum unchanged={config_unchanged}",
        ),
        VideoFailoverCheck(
            "resource_cleanup",
            detector_cleaned
            and manager_cleaned
            and engine_cleaned
            and capture_children_cleaned
            and fixture_children_cleaned
            and temporary_artifacts_cleaned,
            (
                f"detector={detector_cleaned}, manager={manager_cleaned}, "
                f"engine={engine_cleaned}, capture_children={capture_children_cleaned}, "
                f"fixture_children={fixture_children_cleaned}, temporary={temporary_artifacts_cleaned}"
            ),
        ),
    )


__all__ = [
    "MultiStreamOutageEvidence",
    "MultiStreamPhaseEvidence",
    "MultiStreamRTSPFailoverReport",
    "build_multistream_rtsp_checks",
]
