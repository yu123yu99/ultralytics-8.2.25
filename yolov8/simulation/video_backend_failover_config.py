"""Validated settings and isolated overrides for real video failover acceptance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yolov8.simulation.real_backend_failover_config import (
    IsolatedConfigOverlay,
    RealBackendFailoverDrillSettings,
    _MISSING,
    _config_get,
    _finite_float,
    build_real_drill_config_overlay,
    resolve_real_drill_asset,
)
from yolov8.utils.media_sources import is_video_source


_VIDEO_CONFIG_PREFIX = "inference.backend_policy.real_drill.video_soak"


def _positive_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if value is _MISSING or isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if not parsed.is_integer() or parsed <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return int(parsed)


def _non_negative_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if value is _MISSING or isinstance(value, bool):
        raise ValueError(f"{key} must be a non-negative integer")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a non-negative integer") from exc
    if not parsed.is_integer() or parsed < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return int(parsed)


def _required_bool(config: Any, key: str) -> bool:
    value = _config_get(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _provider_names(config: Any, key: str) -> tuple[str, ...]:
    value = _config_get(config, key)
    if (
        value is _MISSING
        or isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
    ):
        raise ValueError(f"{key} must be a non-empty list")
    providers = tuple(dict.fromkeys(str(item or "").strip().lower() for item in value))
    if not providers or any(not provider for provider in providers):
        raise ValueError(f"{key} must contain non-empty provider names")
    return providers


@dataclass(frozen=True, slots=True)
class VideoBackendFailoverSettings:
    """Bounds and acceptance thresholds for the production video runtime."""

    source: Path
    rounds: int
    baseline_frames: int
    frames_per_phase: int
    startup_timeout_sec: float
    phase_timeout_sec: float
    stop_timeout_sec: float
    poll_interval_sec: float
    maximum_frame_gap_ms: float
    maximum_source_frame_gap: int
    maximum_transition_latency_ms: float
    maximum_rss_growth_mb: float
    maximum_gpu_memory_growth_mb: float
    maximum_handle_growth: int
    maximum_thread_growth: int
    maximum_steady_state_rss_growth_mb: float
    maximum_steady_state_gpu_memory_growth_mb: float
    maximum_steady_state_handle_growth: int
    maximum_steady_state_thread_growth: int
    gpu_device_index: int
    require_gpu_telemetry: bool
    gpu_telemetry_providers: tuple[str, ...]
    loop_source: bool
    runtime_integrations_enabled: bool

    @classmethod
    def from_config(cls, config: Any) -> "VideoBackendFailoverSettings":
        prefix = _VIDEO_CONFIG_PREFIX
        source_value = _config_get(config, f"{prefix}.source")
        if source_value is _MISSING or not str(source_value or "").strip():
            raise ValueError(f"{prefix}.source must not be empty")
        source = resolve_real_drill_asset(
            str(source_value),
            config=config,
        )
        if not source.is_file():
            raise ValueError(f"{prefix}.source does not exist: {source}")
        if not is_video_source(source):
            raise ValueError(
                f"{prefix}.source must be a supported local video: {source}"
            )

        settings = cls(
            source=source,
            rounds=_positive_int(config, f"{prefix}.rounds"),
            baseline_frames=_positive_int(config, f"{prefix}.baseline_frames"),
            frames_per_phase=_positive_int(config, f"{prefix}.frames_per_phase"),
            startup_timeout_sec=_finite_float(
                config,
                f"{prefix}.startup_timeout_sec",
                allow_zero=False,
            ),
            phase_timeout_sec=_finite_float(
                config,
                f"{prefix}.phase_timeout_sec",
                allow_zero=False,
            ),
            stop_timeout_sec=_finite_float(
                config,
                f"{prefix}.stop_timeout_sec",
                allow_zero=False,
            ),
            poll_interval_sec=_finite_float(
                config,
                f"{prefix}.poll_interval_sec",
                allow_zero=False,
            ),
            maximum_frame_gap_ms=_finite_float(
                config,
                f"{prefix}.maximum_frame_gap_ms",
                allow_zero=False,
            ),
            maximum_source_frame_gap=_positive_int(
                config,
                f"{prefix}.maximum_source_frame_gap",
            ),
            maximum_transition_latency_ms=_finite_float(
                config,
                f"{prefix}.maximum_transition_latency_ms",
                allow_zero=False,
            ),
            maximum_rss_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_rss_growth_mb",
                allow_zero=True,
            ),
            maximum_gpu_memory_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_gpu_memory_growth_mb",
                allow_zero=True,
            ),
            maximum_handle_growth=_non_negative_int(
                config,
                f"{prefix}.maximum_handle_growth",
            ),
            maximum_thread_growth=_non_negative_int(
                config,
                f"{prefix}.maximum_thread_growth",
            ),
            maximum_steady_state_rss_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_steady_state_rss_growth_mb",
                allow_zero=True,
            ),
            maximum_steady_state_gpu_memory_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_steady_state_gpu_memory_growth_mb",
                allow_zero=True,
            ),
            maximum_steady_state_handle_growth=_non_negative_int(
                config,
                f"{prefix}.maximum_steady_state_handle_growth",
            ),
            maximum_steady_state_thread_growth=_non_negative_int(
                config,
                f"{prefix}.maximum_steady_state_thread_growth",
            ),
            gpu_device_index=_non_negative_int(
                config,
                f"{prefix}.gpu_device_index",
            ),
            require_gpu_telemetry=_required_bool(
                config,
                f"{prefix}.require_gpu_telemetry",
            ),
            gpu_telemetry_providers=_provider_names(
                config,
                f"{prefix}.gpu_telemetry_providers",
            ),
            loop_source=_required_bool(config, f"{prefix}.loop_source"),
            runtime_integrations_enabled=_required_bool(
                config,
                f"{prefix}.runtime_integrations_enabled",
            ),
        )
        if settings.poll_interval_sec >= min(
            settings.startup_timeout_sec,
            settings.phase_timeout_sec,
        ):
            raise ValueError(
                f"{prefix}.poll_interval_sec must be less than startup and phase timeouts"
            )
        return settings

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source"] = str(self.source)
        payload["gpu_telemetry_providers"] = list(self.gpu_telemetry_providers)
        return payload


def build_video_drill_config_overlay(
    base_config: Any,
    drill_settings: RealBackendFailoverDrillSettings,
    video_settings: VideoBackendFailoverSettings,
) -> IsolatedConfigOverlay:
    """Create an in-memory-only runtime configuration for video acceptance."""

    drill_overlay = build_real_drill_config_overlay(base_config, drill_settings)
    overrides = drill_overlay.overrides
    overrides.update(
        {
            "inference.rtsp_loop_local_video": video_settings.loop_source,
            "video.frame_skip": 0,
        }
    )
    return IsolatedConfigOverlay(base_config, overrides)


__all__ = [
    "VideoBackendFailoverSettings",
    "build_video_drill_config_overlay",
]
