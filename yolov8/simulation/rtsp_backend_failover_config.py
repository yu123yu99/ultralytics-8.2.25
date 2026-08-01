"""Validated local-loopback RTSP and backend failover acceptance settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from ipaddress import ip_address
from pathlib import Path
import re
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
from yolov8.simulation.video_backend_failover_config import (
    VideoBackendFailoverSettings,
)


_RTSP_CONFIG_PREFIX = "inference.backend_policy.real_drill.rtsp_soak"
_PATH_PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def _integer(config: Any, key: str, *, minimum: int, maximum: int | None = None) -> int:
    value = _config_get(config, key)
    if value is _MISSING or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if not parsed.is_integer() or parsed < minimum:
        raise ValueError(f"{key} must be an integer greater than or equal to {minimum}")
    result = int(parsed)
    if maximum is not None and result > maximum:
        raise ValueError(f"{key} must be less than or equal to {maximum}")
    return result


def _text(config: Any, key: str, *, allow_empty: bool = False) -> str:
    value = _config_get(config, key)
    if value is _MISSING:
        raise ValueError(f"{key} is required")
    result = str(value or "").strip()
    if not result and not allow_empty:
        raise ValueError(f"{key} must not be empty")
    return result


@dataclass(frozen=True, slots=True)
class RTSPBackendFailoverSettings:
    """Bounds for one local RTSP outage while a backend fault is active."""

    video: VideoBackendFailoverSettings
    source_image: Path
    work_root: Path
    mediamtx_bin: str
    ffmpeg_bin: str
    bind_host: str
    port: int
    path_prefix: str
    rounds: int
    fixture_width: int
    fixture_height: int
    fixture_fps: float
    fixture_frame_count: int
    keyframe_interval: int
    server_ready_timeout_sec: float
    publisher_ready_sec: float
    publisher_ready_timeout_sec: float
    publisher_probe_timeout_sec: float
    publisher_probe_interval_sec: float
    process_stop_timeout_sec: float
    outage_duration_sec: float
    maximum_disconnect_detection_ms: float
    maximum_reconnect_latency_ms: float
    rtsp_open_timeout_ms: int
    rtsp_read_timeout_ms: int
    rtsp_buffer_size: int
    rtsp_backoff_base_sec: float
    rtsp_backoff_max_sec: float
    rtsp_reconnect_exp_base: float
    rtsp_reconnect_jitter_ratio: float
    rtsp_reconnect_check_interval_sec: float
    rtsp_disconnect_timeout_sec: float
    rtsp_process_stop_timeout_sec: float
    rtsp_startup_timeout_sec: float
    rtsp_reconnect_startup_timeout_sec: float
    rtsp_reconnect_probe_timeout_sec: float
    rtsp_reconnect_probe_retry_sec: float

    @classmethod
    def from_config(cls, config: Any) -> "RTSPBackendFailoverSettings":
        prefix = _RTSP_CONFIG_PREFIX
        source_image = resolve_real_drill_asset(
            _text(config, f"{prefix}.source_image"),
            config=config,
        )
        if not source_image.is_file():
            raise ValueError(f"{prefix}.source_image does not exist: {source_image}")
        work_root = resolve_real_drill_asset(
            _text(config, f"{prefix}.work_root"),
            config=config,
        )
        bind_host = _text(config, f"{prefix}.bind_host")
        try:
            bind_address = ip_address(bind_host)
        except ValueError as exc:
            raise ValueError(f"{prefix}.bind_host must be a literal IP address") from exc
        if not bind_address.is_loopback:
            raise ValueError(f"{prefix}.bind_host must be a loopback IP address")
        path_prefix = _text(config, f"{prefix}.path_prefix")
        if not _PATH_PREFIX_PATTERN.fullmatch(path_prefix):
            raise ValueError(
                f"{prefix}.path_prefix may contain only letters, digits, underscores, and hyphens"
            )

        settings = cls(
            video=VideoBackendFailoverSettings.from_config(config),
            source_image=source_image,
            work_root=work_root,
            mediamtx_bin=_text(config, f"{prefix}.mediamtx_bin", allow_empty=True),
            ffmpeg_bin=_text(config, f"{prefix}.ffmpeg_bin", allow_empty=True),
            bind_host=bind_host,
            port=_integer(config, f"{prefix}.port", minimum=0, maximum=65535),
            path_prefix=path_prefix,
            rounds=_integer(config, f"{prefix}.rounds", minimum=1),
            fixture_width=_integer(config, f"{prefix}.fixture_width", minimum=1),
            fixture_height=_integer(config, f"{prefix}.fixture_height", minimum=1),
            fixture_fps=_finite_float(
                config, f"{prefix}.fixture_fps", allow_zero=False
            ),
            fixture_frame_count=_integer(
                config, f"{prefix}.fixture_frame_count", minimum=2
            ),
            keyframe_interval=_integer(
                config, f"{prefix}.keyframe_interval", minimum=1
            ),
            server_ready_timeout_sec=_finite_float(
                config, f"{prefix}.server_ready_timeout_sec", allow_zero=False
            ),
            publisher_ready_sec=_finite_float(
                config, f"{prefix}.publisher_ready_sec", allow_zero=True
            ),
            publisher_ready_timeout_sec=_finite_float(
                config, f"{prefix}.publisher_ready_timeout_sec", allow_zero=False
            ),
            publisher_probe_timeout_sec=_finite_float(
                config, f"{prefix}.publisher_probe_timeout_sec", allow_zero=False
            ),
            publisher_probe_interval_sec=_finite_float(
                config, f"{prefix}.publisher_probe_interval_sec", allow_zero=True
            ),
            process_stop_timeout_sec=_finite_float(
                config, f"{prefix}.process_stop_timeout_sec", allow_zero=False
            ),
            outage_duration_sec=_finite_float(
                config, f"{prefix}.outage_duration_sec", allow_zero=False
            ),
            maximum_disconnect_detection_ms=_finite_float(
                config,
                f"{prefix}.maximum_disconnect_detection_ms",
                allow_zero=False,
            ),
            maximum_reconnect_latency_ms=_finite_float(
                config,
                f"{prefix}.maximum_reconnect_latency_ms",
                allow_zero=False,
            ),
            rtsp_open_timeout_ms=_integer(
                config, f"{prefix}.rtsp_open_timeout_ms", minimum=1
            ),
            rtsp_read_timeout_ms=_integer(
                config, f"{prefix}.rtsp_read_timeout_ms", minimum=1
            ),
            rtsp_buffer_size=_integer(
                config, f"{prefix}.rtsp_buffer_size", minimum=1
            ),
            rtsp_backoff_base_sec=_finite_float(
                config, f"{prefix}.rtsp_backoff_base_sec", allow_zero=False
            ),
            rtsp_backoff_max_sec=_finite_float(
                config, f"{prefix}.rtsp_backoff_max_sec", allow_zero=False
            ),
            rtsp_reconnect_exp_base=_finite_float(
                config, f"{prefix}.rtsp_reconnect_exp_base", allow_zero=False
            ),
            rtsp_reconnect_jitter_ratio=_finite_float(
                config, f"{prefix}.rtsp_reconnect_jitter_ratio", allow_zero=True
            ),
            rtsp_reconnect_check_interval_sec=_finite_float(
                config,
                f"{prefix}.rtsp_reconnect_check_interval_sec",
                allow_zero=False,
            ),
            rtsp_disconnect_timeout_sec=_finite_float(
                config,
                f"{prefix}.rtsp_disconnect_timeout_sec",
                allow_zero=False,
            ),
            rtsp_process_stop_timeout_sec=_finite_float(
                config,
                f"{prefix}.rtsp_process_stop_timeout_sec",
                allow_zero=False,
            ),
            rtsp_startup_timeout_sec=_finite_float(
                config, f"{prefix}.rtsp_startup_timeout_sec", allow_zero=False
            ),
            rtsp_reconnect_startup_timeout_sec=_finite_float(
                config,
                f"{prefix}.rtsp_reconnect_startup_timeout_sec",
                allow_zero=False,
            ),
            rtsp_reconnect_probe_timeout_sec=_finite_float(
                config,
                f"{prefix}.rtsp_reconnect_probe_timeout_sec",
                allow_zero=False,
            ),
            rtsp_reconnect_probe_retry_sec=_finite_float(
                config,
                f"{prefix}.rtsp_reconnect_probe_retry_sec",
                allow_zero=False,
            ),
        )
        if settings.port == 0 and settings.bind_host != "127.0.0.1":
            raise ValueError(f"{prefix}.port=0 currently requires bind_host=127.0.0.1")
        if settings.rtsp_backoff_max_sec < settings.rtsp_backoff_base_sec:
            raise ValueError(
                f"{prefix}.rtsp_backoff_max_sec must be greater than or equal to rtsp_backoff_base_sec"
            )
        if settings.rtsp_reconnect_exp_base < 1.0:
            raise ValueError(f"{prefix}.rtsp_reconnect_exp_base must be at least 1")
        if settings.rtsp_reconnect_jitter_ratio > 1.0:
            raise ValueError(f"{prefix}.rtsp_reconnect_jitter_ratio must not exceed 1")
        if settings.outage_duration_sec <= settings.rtsp_disconnect_timeout_sec:
            raise ValueError(
                f"{prefix}.outage_duration_sec must exceed rtsp_disconnect_timeout_sec"
            )
        if (
            settings.maximum_disconnect_detection_ms
            < settings.rtsp_disconnect_timeout_sec * 1000.0
        ):
            raise ValueError(
                f"{prefix}.maximum_disconnect_detection_ms must cover rtsp_disconnect_timeout_sec"
            )
        return settings

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_image"] = str(self.source_image)
        payload["work_root"] = str(self.work_root)
        payload["video"] = self.video.as_dict()
        return payload


def build_rtsp_drill_config_overlay(
    base_config: Any,
    drill_settings: RealBackendFailoverDrillSettings,
    settings: RTSPBackendFailoverSettings,
) -> IsolatedConfigOverlay:
    """Create an in-memory production runtime tuned for bounded RTSP recovery."""

    drill_overlay = build_real_drill_config_overlay(base_config, drill_settings)
    overrides = drill_overlay.overrides
    overrides.update(
        {
            "video.frame_skip": 0,
            "webcam.retry_interval": settings.video.poll_interval_sec,
            "inference.rtsp_loop_local_video": False,
            "inference.rtsp_open_timeout_ms": settings.rtsp_open_timeout_ms,
            "inference.rtsp_read_timeout_ms": settings.rtsp_read_timeout_ms,
            "inference.rtsp_capture_options": "rtsp_transport;tcp",
            "inference.rtsp_buffer_size": settings.rtsp_buffer_size,
            "inference.rtsp_backoff_base_sec": settings.rtsp_backoff_base_sec,
            "inference.rtsp_backoff_max_sec": settings.rtsp_backoff_max_sec,
            "inference.rtsp_reconnect_exp_base": settings.rtsp_reconnect_exp_base,
            "inference.rtsp_reconnect_jitter_ratio": (
                settings.rtsp_reconnect_jitter_ratio
            ),
            "inference.rtsp_reconnect_check_interval_sec": (
                settings.rtsp_reconnect_check_interval_sec
            ),
            "inference.rtsp_disconnect_timeout_sec": (
                settings.rtsp_disconnect_timeout_sec
            ),
            "inference.rtsp_process_stop_timeout_sec": (
                settings.rtsp_process_stop_timeout_sec
            ),
            "inference.rtsp_startup_timeout_sec": settings.rtsp_startup_timeout_sec,
            "inference.rtsp_reconnect_startup_timeout_sec": (
                settings.rtsp_reconnect_startup_timeout_sec
            ),
            "inference.rtsp_reconnect_probe_enabled": True,
            "inference.rtsp_reconnect_probe_timeout_sec": (
                settings.rtsp_reconnect_probe_timeout_sec
            ),
            "inference.rtsp_reconnect_probe_retry_sec": (
                settings.rtsp_reconnect_probe_retry_sec
            ),
        }
    )
    return IsolatedConfigOverlay(base_config, overrides)


__all__ = [
    "RTSPBackendFailoverSettings",
    "build_rtsp_drill_config_overlay",
]
