"""Evidence and checks for combined local RTSP and backend failover acceptance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.rtsp_backend_failover_config import (
    RTSPBackendFailoverSettings,
)
from yolov8.simulation.video_backend_failover_report import (
    VideoFailoverCheck,
    VideoPhaseEvidence,
)


@dataclass(frozen=True, slots=True)
class RTSPCombinedRoundEvidence:
    round_index: int
    failover_elapsed_ms: float
    disconnect_detection_ms: float
    publisher_offline_ms: float
    reconnect_elapsed_ms: float
    recovery_elapsed_ms: float
    fault_attempt_count: int
    reconnect_count_before: int
    reconnect_count_after: int
    publisher_pid_before: int
    publisher_pid_after: int
    stream_session_before: str
    stream_session_after: str
    frames_while_publisher_stopped: int
    manager_reconnecting_seen: bool
    runtime_reconnecting_seen: bool
    degraded_before_outage: VideoPhaseEvidence
    degraded_after_reconnect: VideoPhaseEvidence
    recovered: VideoPhaseEvidence
    recovery_state: str
    recovery_attempt_count: int

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["degraded_before_outage"] = self.degraded_before_outage.as_dict()
        payload["degraded_after_reconnect"] = self.degraded_after_reconnect.as_dict()
        payload["recovered"] = self.recovered.as_dict()
        return payload


@dataclass(frozen=True, slots=True)
class RTSPBackendFailoverReport:
    passed: bool
    source: str
    expected_emergency_backend: str
    rounds_requested: int
    rounds_completed: int
    frame_totals: dict[str, Any]
    baseline: VideoPhaseEvidence
    rounds: tuple[RTSPCombinedRoundEvidence, ...]
    resources: tuple[SoakResourceSnapshot, ...]
    resource_trend: dict[str, Any]
    final_stream_status: dict[str, Any]
    fixture: dict[str, Any]
    fault_injection: dict[str, Any]
    config_integrity: dict[str, Any]
    thresholds: dict[str, Any]
    runtime_overrides: dict[str, Any]
    checks: tuple[VideoFailoverCheck, ...]
    runtime_errors: tuple[str, ...]
    backend_status_history: tuple[dict[str, Any], ...]
    runtime_state_history: tuple[str, ...]
    safety: dict[str, Any]
    elapsed_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": "real_rtsp_backend_soak",
            "passed": self.passed,
            "source": self.source,
            "expected_emergency_backend": self.expected_emergency_backend,
            "rounds_requested": self.rounds_requested,
            "rounds_completed": self.rounds_completed,
            "frame_totals": dict(self.frame_totals),
            "baseline": self.baseline.as_dict(),
            "rounds": [item.as_dict() for item in self.rounds],
            "resources": [item.as_dict() for item in self.resources],
            "resource_trend": dict(self.resource_trend),
            "final_stream_status": dict(self.final_stream_status),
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
            "runtime_state_history": list(self.runtime_state_history),
            "safety": dict(self.safety),
            "elapsed_ms": self.elapsed_ms,
        }


def build_rtsp_checks(
    *,
    settings: RTSPBackendFailoverSettings,
    expected_emergency_backend: str,
    baseline: VideoPhaseEvidence,
    rounds: tuple[RTSPCombinedRoundEvidence, ...],
    frame_totals: dict[str, Any],
    resource_trend: dict[str, Any],
    fault_attempt_count: int,
    runtime_errors: tuple[str, ...],
    config_unchanged: bool,
    notifications_disabled: bool,
    loopback_only: bool,
    thread_cleaned: bool,
    capture_children_cleaned: bool,
    fixture_children_cleaned: bool,
    temporary_artifacts_cleaned: bool,
) -> tuple[VideoFailoverCheck, ...]:
    video = settings.video
    rounds_complete = len(rounds) == settings.rounds
    phase_volume_ready = rounds_complete and all(
        item.degraded_before_outage.frame_count >= video.frames_per_phase
        and item.degraded_after_reconnect.frame_count >= video.frames_per_phase
        and item.recovered.frame_count >= video.frames_per_phase
        for item in rounds
    )
    emergency_ready = rounds_complete and all(
        phase.backend == expected_emergency_backend
        and phase.admission == "emergency"
        and phase.acceptance == "passed"
        and phase.degraded
        for item in rounds
        for phase in (item.degraded_before_outage, item.degraded_after_reconnect)
    )
    reconnect_ready = rounds_complete and all(
        item.manager_reconnecting_seen
        and item.runtime_reconnecting_seen
        and item.reconnect_count_after > item.reconnect_count_before
        and item.stream_session_before
        and item.stream_session_after
        and item.stream_session_before != item.stream_session_after
        for item in rounds
    )
    recovery_ready = rounds_complete and all(
        item.recovered.admission == "production"
        and item.recovered.acceptance == "passed"
        and not item.recovered.degraded
        and item.recovery_state == "recovered"
        and item.recovery_attempt_count >= 1
        for item in rounds
    )
    overlap_ready = rounds_complete and all(
        item.fault_attempt_count >= 1
        and item.publisher_offline_ms >= settings.outage_duration_sec * 1000.0
        and item.degraded_before_outage.degraded
        and item.degraded_after_reconnect.degraded
        for item in rounds
    )
    maximum_transition_ms = max(
        (
            value
            for item in rounds
            for value in (item.failover_elapsed_ms, item.recovery_elapsed_ms)
        ),
        default=0.0,
    )
    maximum_disconnect_ms = max(
        (item.disconnect_detection_ms for item in rounds), default=0.0
    )
    maximum_reconnect_ms = max(
        (item.reconnect_elapsed_ms for item in rounds), default=0.0
    )

    rss_growth = resource_trend.get("rss_positive_growth_mb")
    gpu_growth = resource_trend.get("gpu_process_positive_growth_mb")
    handle_growth = resource_trend.get("handle_positive_growth")
    thread_growth = resource_trend.get("thread_positive_growth")
    steady_rss_growth = resource_trend.get("steady_state_rss_positive_growth_mb")
    steady_gpu_growth = resource_trend.get(
        "steady_state_gpu_process_positive_growth_mb"
    )
    steady_handle_growth = resource_trend.get("steady_state_handle_positive_growth")
    steady_thread_growth = resource_trend.get("steady_state_thread_positive_growth")
    gpu_observed = gpu_growth is not None
    gpu_passed = (
        gpu_observed and gpu_growth <= video.maximum_gpu_memory_growth_mb
        if video.require_gpu_telemetry
        else not gpu_observed or gpu_growth <= video.maximum_gpu_memory_growth_mb
    )

    return (
        VideoFailoverCheck(
            "baseline_production_rtsp",
            baseline.frame_count >= video.baseline_frames
            and baseline.admission == "production"
            and baseline.acceptance == "passed"
            and not baseline.degraded,
            f"backend={baseline.backend}, frames={baseline.frame_count}",
        ),
        VideoFailoverCheck(
            "combined_rounds_completed",
            rounds_complete and phase_volume_ready,
            f"completed={len(rounds)}/{settings.rounds}, phase_frames_ready={phase_volume_ready}",
        ),
        VideoFailoverCheck(
            "accepted_emergency_across_outage",
            emergency_ready,
            f"expected={expected_emergency_backend}",
        ),
        VideoFailoverCheck(
            "overlapping_backend_and_stream_faults",
            overlap_ready and fault_attempt_count >= settings.rounds,
            f"fault_attempts={fault_attempt_count}, offline_ms={[item.publisher_offline_ms for item in rounds]}",
        ),
        VideoFailoverCheck(
            "disconnect_detected_by_production_runtime",
            rounds_complete
            and all(
                item.manager_reconnecting_seen and item.runtime_reconnecting_seen
                for item in rounds
            ),
            (
                "manager/runtime="
                f"{[(item.manager_reconnecting_seen, item.runtime_reconnecting_seen) for item in rounds]}"
            ),
        ),
        VideoFailoverCheck(
            "automatic_rtsp_reconnect",
            reconnect_ready,
            f"reconnect_counts={[(item.reconnect_count_before, item.reconnect_count_after) for item in rounds]}",
        ),
        VideoFailoverCheck(
            "automatic_backend_recovery",
            recovery_ready,
            f"states={[item.recovery_state for item in rounds]}",
        ),
        VideoFailoverCheck(
            "processed_frame_continuity_across_sessions",
            frame_totals["frame_index_regressions"] == 0
            and frame_totals["source_frame_regressions"] == 0
            and frame_totals["stream_session_count"] >= settings.rounds + 1,
            (
                f"processed_regressions={frame_totals['frame_index_regressions']}, "
                f"source_regressions={frame_totals['source_frame_regressions']}, "
                f"stream_sessions={frame_totals['stream_session_count']}"
            ),
        ),
        VideoFailoverCheck(
            "bounded_frame_gap",
            frame_totals["maximum_frame_gap_ms"] <= video.maximum_frame_gap_ms
            and frame_totals["maximum_source_frame_gap"]
            <= video.maximum_source_frame_gap,
            (
                f"time_ms={frame_totals['maximum_frame_gap_ms']}/{video.maximum_frame_gap_ms}, "
                f"source_frames={frame_totals['maximum_source_frame_gap']}/{video.maximum_source_frame_gap}"
            ),
        ),
        VideoFailoverCheck(
            "bounded_fault_transition_latency",
            maximum_transition_ms <= video.maximum_transition_latency_ms,
            f"maximum_ms={maximum_transition_ms}, limit_ms={video.maximum_transition_latency_ms}",
        ),
        VideoFailoverCheck(
            "bounded_disconnect_detection",
            maximum_disconnect_ms <= settings.maximum_disconnect_detection_ms,
            f"maximum_ms={maximum_disconnect_ms}, limit_ms={settings.maximum_disconnect_detection_ms}",
        ),
        VideoFailoverCheck(
            "bounded_rtsp_reconnect",
            maximum_reconnect_ms <= settings.maximum_reconnect_latency_ms,
            f"maximum_ms={maximum_reconnect_ms}, limit_ms={settings.maximum_reconnect_latency_ms}",
        ),
        VideoFailoverCheck(
            "runtime_reliability",
            not runtime_errors,
            "ok" if not runtime_errors else "; ".join(runtime_errors),
        ),
        VideoFailoverCheck(
            "rss_growth",
            rss_growth is not None and rss_growth <= video.maximum_rss_growth_mb,
            f"growth_mb={rss_growth}, limit_mb={video.maximum_rss_growth_mb}",
        ),
        VideoFailoverCheck(
            "gpu_memory_growth",
            gpu_passed,
            f"observed={gpu_observed}, growth_mb={gpu_growth}, limit_mb={video.maximum_gpu_memory_growth_mb}",
        ),
        VideoFailoverCheck(
            "handle_runtime_footprint",
            handle_growth is not None and handle_growth <= video.maximum_handle_growth,
            f"growth={handle_growth}, limit={video.maximum_handle_growth}",
        ),
        VideoFailoverCheck(
            "thread_runtime_footprint",
            thread_growth is not None and thread_growth <= video.maximum_thread_growth,
            f"growth={thread_growth}, limit={video.maximum_thread_growth}",
        ),
        VideoFailoverCheck(
            "steady_state_rss_growth",
            steady_rss_growth is not None
            and steady_rss_growth <= video.maximum_steady_state_rss_growth_mb,
            f"growth_mb={steady_rss_growth}, limit_mb={video.maximum_steady_state_rss_growth_mb}",
        ),
        VideoFailoverCheck(
            "steady_state_gpu_memory_growth",
            (
                steady_gpu_growth is not None
                and steady_gpu_growth
                <= video.maximum_steady_state_gpu_memory_growth_mb
            )
            if video.require_gpu_telemetry
            else (
                steady_gpu_growth is None
                or steady_gpu_growth
                <= video.maximum_steady_state_gpu_memory_growth_mb
            ),
            f"growth_mb={steady_gpu_growth}, limit_mb={video.maximum_steady_state_gpu_memory_growth_mb}",
        ),
        VideoFailoverCheck(
            "steady_state_handle_growth",
            steady_handle_growth is not None
            and steady_handle_growth <= video.maximum_steady_state_handle_growth,
            f"growth={steady_handle_growth}, limit={video.maximum_steady_state_handle_growth}",
        ),
        VideoFailoverCheck(
            "steady_state_thread_growth",
            steady_thread_growth is not None
            and steady_thread_growth <= video.maximum_steady_state_thread_growth,
            f"growth={steady_thread_growth}, limit={video.maximum_steady_state_thread_growth}",
        ),
        VideoFailoverCheck(
            "loopback_only_and_integrations_disabled",
            loopback_only
            and notifications_disabled
            and not video.runtime_integrations_enabled,
            (
                f"loopback_only={loopback_only}, notifications_disabled={notifications_disabled}, "
                f"runtime_integrations_enabled={video.runtime_integrations_enabled}"
            ),
        ),
        VideoFailoverCheck(
            "formal_config_unchanged",
            config_unchanged,
            f"source config checksum unchanged={config_unchanged}",
        ),
        VideoFailoverCheck(
            "resource_cleanup",
            thread_cleaned
            and capture_children_cleaned
            and fixture_children_cleaned
            and temporary_artifacts_cleaned,
            (
                f"video_thread={thread_cleaned}, capture_children={capture_children_cleaned}, "
                f"fixture_children={fixture_children_cleaned}, temporary_artifacts={temporary_artifacts_cleaned}"
            ),
        ),
    )


__all__ = [
    "RTSPBackendFailoverReport",
    "RTSPCombinedRoundEvidence",
    "build_rtsp_checks",
]
