"""Validated settings for multi-stream RTSP isolation under backend failover."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from yolov8.simulation.real_backend_failover_config import (
    IsolatedConfigOverlay,
    RealBackendFailoverDrillSettings,
)
from yolov8.simulation.rtsp_backend_failover_config import (
    RTSPBackendFailoverSettings,
    _finite_float,
    _integer,
    build_rtsp_drill_config_overlay,
)


_PREFIX = "inference.backend_policy.real_drill.multistream_rtsp_soak"


@dataclass(frozen=True, slots=True)
class MultiStreamRTSPFailoverSettings:
    """Acceptance bounds for isolating one failed stream from its peers."""

    rtsp: RTSPBackendFailoverSettings
    stream_count: int
    target_stream_index: int
    outage_cycles: int
    baseline_results_per_stream: int
    degraded_results_per_stream: int
    post_reconnect_results_per_stream: int
    recovered_results_per_stream: int
    minimum_unaffected_results_during_outage: int
    stability_window_sec: float
    stability_timeout_sec: float
    maximum_stable_frame_age_sec: float
    phase_timeout_sec: float
    poll_interval_sec: float
    maximum_unaffected_result_gap_ms: float
    maximum_batch_latency_ms: float

    @classmethod
    def from_config(cls, config: Any) -> "MultiStreamRTSPFailoverSettings":
        prefix = _PREFIX
        settings = cls(
            rtsp=RTSPBackendFailoverSettings.from_config(config),
            stream_count=_integer(
                config, f"{prefix}.stream_count", minimum=2, maximum=32
            ),
            target_stream_index=_integer(
                config, f"{prefix}.target_stream_index", minimum=0
            ),
            outage_cycles=_integer(
                config, f"{prefix}.outage_cycles", minimum=1
            ),
            baseline_results_per_stream=_integer(
                config, f"{prefix}.baseline_results_per_stream", minimum=1
            ),
            degraded_results_per_stream=_integer(
                config, f"{prefix}.degraded_results_per_stream", minimum=1
            ),
            post_reconnect_results_per_stream=_integer(
                config,
                f"{prefix}.post_reconnect_results_per_stream",
                minimum=1,
            ),
            recovered_results_per_stream=_integer(
                config, f"{prefix}.recovered_results_per_stream", minimum=1
            ),
            minimum_unaffected_results_during_outage=_integer(
                config,
                f"{prefix}.minimum_unaffected_results_during_outage",
                minimum=1,
            ),
            stability_window_sec=_finite_float(
                config, f"{prefix}.stability_window_sec", allow_zero=False
            ),
            stability_timeout_sec=_finite_float(
                config, f"{prefix}.stability_timeout_sec", allow_zero=False
            ),
            maximum_stable_frame_age_sec=_finite_float(
                config,
                f"{prefix}.maximum_stable_frame_age_sec",
                allow_zero=False,
            ),
            phase_timeout_sec=_finite_float(
                config, f"{prefix}.phase_timeout_sec", allow_zero=False
            ),
            poll_interval_sec=_finite_float(
                config, f"{prefix}.poll_interval_sec", allow_zero=True
            ),
            maximum_unaffected_result_gap_ms=_finite_float(
                config,
                f"{prefix}.maximum_unaffected_result_gap_ms",
                allow_zero=False,
            ),
            maximum_batch_latency_ms=_finite_float(
                config, f"{prefix}.maximum_batch_latency_ms", allow_zero=False
            ),
        )
        if settings.target_stream_index >= settings.stream_count:
            raise ValueError(
                f"{prefix}.target_stream_index must be less than stream_count"
            )
        if settings.stability_timeout_sec <= settings.stability_window_sec:
            raise ValueError(
                f"{prefix}.stability_timeout_sec must exceed stability_window_sec"
            )
        return settings

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rtsp"] = self.rtsp.as_dict()
        return payload


def build_multistream_rtsp_config_overlay(
    base_config: Any,
    drill_settings: RealBackendFailoverDrillSettings,
    settings: MultiStreamRTSPFailoverSettings,
) -> IsolatedConfigOverlay:
    """Create an in-memory asynchronous four-stream production runtime."""

    overlay = build_rtsp_drill_config_overlay(
        base_config,
        drill_settings,
        settings.rtsp,
    )
    overrides = overlay.overrides
    overrides.update(
        {
            "multi_camera.max_sources": settings.stream_count,
            "multi_camera.sync_mode": False,
            "multi_camera.frame_skip": 0,
            "multi_camera.fps_target": settings.rtsp.fixture_fps,
            "multi_camera.idle_wait_sec": settings.poll_interval_sec,
        }
    )
    return IsolatedConfigOverlay(base_config, overrides)


__all__ = [
    "MultiStreamRTSPFailoverSettings",
    "build_multistream_rtsp_config_overlay",
]
