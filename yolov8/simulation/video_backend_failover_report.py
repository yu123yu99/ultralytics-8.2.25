"""Evidence model and acceptance checks for real video backend failover."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any

from yolov8.simulation.backend_failover_soak_resources import (
    SoakResourceSnapshot,
)
from yolov8.simulation.video_backend_failover_config import (
    VideoBackendFailoverSettings,
)
from yolov8.simulation.video_backend_failover_runtime import VideoFrameRecord


@dataclass(frozen=True, slots=True)
class VideoFailoverCheck:
    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VideoPhaseEvidence:
    phase: str
    round_index: int
    frame_count: int
    first_frame_index: int
    last_frame_index: int
    first_source_frame_id: int
    last_source_frame_id: int
    stream_session_count: int
    average_fps: float
    maximum_frame_gap_ms: float
    maximum_source_frame_gap: int
    backend: str
    device: str
    model_path: str
    admission: str
    acceptance: str
    degraded: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VideoRoundEvidence:
    round_index: int
    failover_elapsed_ms: float
    recovery_elapsed_ms: float
    fault_attempt_count: int
    degraded: VideoPhaseEvidence
    recovered: VideoPhaseEvidence
    recovery_state: str
    recovery_attempt_count: int

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["degraded"] = self.degraded.as_dict()
        payload["recovered"] = self.recovered.as_dict()
        return payload


@dataclass(frozen=True, slots=True)
class VideoBackendFailoverReport:
    passed: bool
    source: str
    expected_emergency_backend: str
    rounds_requested: int
    rounds_completed: int
    frame_totals: dict[str, Any]
    baseline: VideoPhaseEvidence
    rounds: tuple[VideoRoundEvidence, ...]
    resources: tuple[SoakResourceSnapshot, ...]
    resource_trend: dict[str, Any]
    stream_status: dict[str, Any]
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
            "mode": "real_video_soak",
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
            "stream_status": dict(self.stream_status),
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


def build_phase_evidence(
    *,
    phase: str,
    round_index: int,
    frames: tuple[VideoFrameRecord, ...],
    status: dict[str, Any],
) -> VideoPhaseEvidence:
    """Summarize a stable video phase and its selected backend."""

    emitted_gaps = [
        (current.emitted_timestamp - previous.emitted_timestamp) * 1000.0
        for previous, current in zip(frames, frames[1:])
    ]
    source_gaps = [
        current.source_frame_id - previous.source_frame_id
        for previous, current in zip(frames, frames[1:])
        if current.stream_session_id == previous.stream_session_id
        and current.source_frame_id > 0
        and previous.source_frame_id > 0
    ]
    sessions = {frame.stream_session_id for frame in frames if frame.stream_session_id}
    fps_values = [frame.fps for frame in frames if frame.fps > 0.0]
    first = frames[0] if frames else None
    last = frames[-1] if frames else None
    return VideoPhaseEvidence(
        phase=phase,
        round_index=round_index,
        frame_count=len(frames),
        first_frame_index=first.frame_index if first else 0,
        last_frame_index=last.frame_index if last else 0,
        first_source_frame_id=first.source_frame_id if first else 0,
        last_source_frame_id=last.source_frame_id if last else 0,
        stream_session_count=len(sessions),
        average_fps=round(fmean(fps_values), 3) if fps_values else 0.0,
        maximum_frame_gap_ms=round(max(emitted_gaps, default=0.0), 3),
        maximum_source_frame_gap=max(source_gaps, default=0),
        backend=str(status.get("backend") or ""),
        device=str(status.get("device") or ""),
        model_path=str(status.get("model_path") or ""),
        admission=str(status.get("admission") or ""),
        acceptance=str(status.get("acceptance") or ""),
        degraded=bool(status.get("degraded")),
    )


def summarize_frame_continuity(
    frames: tuple[VideoFrameRecord, ...],
) -> dict[str, Any]:
    frame_regressions = sum(
        current.frame_index <= previous.frame_index
        for previous, current in zip(frames, frames[1:])
    )
    source_regressions = sum(
        current.source_frame_id <= previous.source_frame_id
        for previous, current in zip(frames, frames[1:])
        if current.stream_session_id == previous.stream_session_id
        and current.source_frame_id > 0
        and previous.source_frame_id > 0
    )
    source_gaps = [
        current.source_frame_id - previous.source_frame_id
        for previous, current in zip(frames, frames[1:])
        if current.stream_session_id == previous.stream_session_id
        and current.source_frame_id > 0
        and previous.source_frame_id > 0
    ]
    emitted_gaps = [
        (current.emitted_timestamp - previous.emitted_timestamp) * 1000.0
        for previous, current in zip(frames, frames[1:])
    ]
    sessions = {frame.stream_session_id for frame in frames if frame.stream_session_id}
    return {
        "processed_frames": len(frames),
        "first_frame_index": frames[0].frame_index if frames else 0,
        "last_frame_index": frames[-1].frame_index if frames else 0,
        "frame_index_regressions": frame_regressions,
        "source_frame_regressions": source_regressions,
        "stream_session_count": len(sessions),
        "maximum_source_frame_gap": max(source_gaps, default=0),
        "maximum_frame_gap_ms": round(max(emitted_gaps, default=0.0), 3),
    }


def build_video_checks(
    *,
    video_settings: VideoBackendFailoverSettings,
    expected_emergency_backend: str,
    baseline: VideoPhaseEvidence,
    rounds: tuple[VideoRoundEvidence, ...],
    frame_totals: dict[str, Any],
    resource_trend: dict[str, Any],
    fault_attempt_count: int,
    runtime_errors: tuple[str, ...],
    config_unchanged: bool,
    notifications_disabled: bool,
    thread_cleaned: bool,
    capture_children_cleaned: bool,
) -> tuple[VideoFailoverCheck, ...]:
    phase_frames_ready = (
        baseline.frame_count >= video_settings.baseline_frames
        and len(rounds) == video_settings.rounds
        and all(
            item.degraded.frame_count >= video_settings.frames_per_phase
            and item.recovered.frame_count >= video_settings.frames_per_phase
            for item in rounds
        )
    )
    emergency_ready = len(rounds) == video_settings.rounds and all(
        item.degraded.backend == expected_emergency_backend
        and item.degraded.admission == "emergency"
        and item.degraded.acceptance == "passed"
        and item.degraded.degraded
        for item in rounds
    )
    production_recovered = len(rounds) == video_settings.rounds and all(
        item.recovered.admission == "production"
        and item.recovered.acceptance == "passed"
        and not item.recovered.degraded
        and item.recovery_state == "recovered"
        and item.recovery_attempt_count >= 1
        for item in rounds
    )
    transition_latency = max(
        (
            value
            for item in rounds
            for value in (item.failover_elapsed_ms, item.recovery_elapsed_ms)
        ),
        default=0.0,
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
        gpu_observed and gpu_growth <= video_settings.maximum_gpu_memory_growth_mb
        if video_settings.require_gpu_telemetry
        else not gpu_observed
        or gpu_growth <= video_settings.maximum_gpu_memory_growth_mb
    )
    return (
        VideoFailoverCheck(
            "baseline_production_video",
            baseline.admission == "production"
            and baseline.acceptance == "passed"
            and not baseline.degraded,
            f"backend={baseline.backend}, frames={baseline.frame_count}",
        ),
        VideoFailoverCheck(
            "phase_frame_volume",
            phase_frames_ready,
            (
                f"baseline={baseline.frame_count}, "
                f"round_frames={[(item.degraded.frame_count, item.recovered.frame_count) for item in rounds]}"
            ),
        ),
        VideoFailoverCheck(
            "repeated_fault_injection",
            len(rounds) == video_settings.rounds
            and fault_attempt_count >= video_settings.rounds
            and all(item.fault_attempt_count >= 1 for item in rounds),
            f"attempts={fault_attempt_count}, rounds={video_settings.rounds}",
        ),
        VideoFailoverCheck(
            "accepted_emergency_each_round",
            emergency_ready,
            f"expected={expected_emergency_backend}, observed={[item.degraded.backend for item in rounds]}",
        ),
        VideoFailoverCheck(
            "automatic_recovery_each_round",
            production_recovered,
            f"states={[item.recovery_state for item in rounds]}",
        ),
        VideoFailoverCheck(
            "processed_frame_continuity",
            frame_totals["frame_index_regressions"] == 0
            and frame_totals["source_frame_regressions"] == 0
            and frame_totals["stream_session_count"] == 1,
            (
                f"processed_regressions={frame_totals['frame_index_regressions']}, "
                f"source_regressions={frame_totals['source_frame_regressions']}, "
                f"sessions={frame_totals['stream_session_count']}"
            ),
        ),
        VideoFailoverCheck(
            "bounded_frame_gap",
            frame_totals["maximum_frame_gap_ms"] <= video_settings.maximum_frame_gap_ms
            and frame_totals["maximum_source_frame_gap"]
            <= video_settings.maximum_source_frame_gap,
            (
                f"time_ms={frame_totals['maximum_frame_gap_ms']}/"
                f"{video_settings.maximum_frame_gap_ms}, source_frames="
                f"{frame_totals['maximum_source_frame_gap']}/"
                f"{video_settings.maximum_source_frame_gap}"
            ),
        ),
        VideoFailoverCheck(
            "transition_latency",
            transition_latency <= video_settings.maximum_transition_latency_ms,
            f"maximum_ms={round(transition_latency, 3)}, limit_ms={video_settings.maximum_transition_latency_ms}",
        ),
        VideoFailoverCheck(
            "runtime_reliability",
            not runtime_errors,
            "ok" if not runtime_errors else "; ".join(runtime_errors),
        ),
        VideoFailoverCheck(
            "rss_growth",
            rss_growth is not None
            and rss_growth <= video_settings.maximum_rss_growth_mb,
            f"growth_mb={rss_growth}, limit_mb={video_settings.maximum_rss_growth_mb}",
        ),
        VideoFailoverCheck(
            "gpu_memory_growth",
            gpu_passed,
            (
                f"observed={gpu_observed}, growth_mb={gpu_growth}, "
                f"limit_mb={video_settings.maximum_gpu_memory_growth_mb}"
            ),
        ),
        VideoFailoverCheck(
            "handle_runtime_footprint",
            handle_growth is not None
            and handle_growth <= video_settings.maximum_handle_growth,
            f"growth={handle_growth}, limit={video_settings.maximum_handle_growth}",
        ),
        VideoFailoverCheck(
            "thread_runtime_footprint",
            thread_growth is not None
            and thread_growth <= video_settings.maximum_thread_growth,
            f"growth={thread_growth}, limit={video_settings.maximum_thread_growth}",
        ),
        VideoFailoverCheck(
            "steady_state_rss_growth",
            steady_rss_growth is not None
            and steady_rss_growth <= video_settings.maximum_steady_state_rss_growth_mb,
            (
                f"growth_mb={steady_rss_growth}, limit_mb="
                f"{video_settings.maximum_steady_state_rss_growth_mb}"
            ),
        ),
        VideoFailoverCheck(
            "steady_state_gpu_memory_growth",
            (
                steady_gpu_growth is not None
                and steady_gpu_growth
                <= video_settings.maximum_steady_state_gpu_memory_growth_mb
            )
            if video_settings.require_gpu_telemetry
            else (
                steady_gpu_growth is None
                or steady_gpu_growth
                <= video_settings.maximum_steady_state_gpu_memory_growth_mb
            ),
            (
                f"growth_mb={steady_gpu_growth}, limit_mb="
                f"{video_settings.maximum_steady_state_gpu_memory_growth_mb}"
            ),
        ),
        VideoFailoverCheck(
            "steady_state_handle_growth",
            steady_handle_growth is not None
            and steady_handle_growth
            <= video_settings.maximum_steady_state_handle_growth,
            (
                f"growth={steady_handle_growth}, limit="
                f"{video_settings.maximum_steady_state_handle_growth}"
            ),
        ),
        VideoFailoverCheck(
            "steady_state_thread_growth",
            steady_thread_growth is not None
            and steady_thread_growth
            <= video_settings.maximum_steady_state_thread_growth,
            (
                f"growth={steady_thread_growth}, limit="
                f"{video_settings.maximum_steady_state_thread_growth}"
            ),
        ),
        VideoFailoverCheck(
            "isolated_runtime_side_effects",
            notifications_disabled and not video_settings.runtime_integrations_enabled,
            (
                f"backend_notifications_disabled={notifications_disabled}, "
                f"frame_integrations_enabled={video_settings.runtime_integrations_enabled}"
            ),
        ),
        VideoFailoverCheck(
            "formal_config_unchanged",
            config_unchanged,
            f"source config checksum unchanged={config_unchanged}",
        ),
        VideoFailoverCheck(
            "resource_cleanup",
            thread_cleaned and capture_children_cleaned,
            (
                f"video_thread_cleaned={thread_cleaned}, "
                f"capture_children_cleaned={capture_children_cleaned}"
            ),
        ),
    )


__all__ = [
    "VideoBackendFailoverReport",
    "VideoFailoverCheck",
    "VideoPhaseEvidence",
    "VideoRoundEvidence",
    "build_phase_evidence",
    "build_video_checks",
    "summarize_frame_continuity",
]
