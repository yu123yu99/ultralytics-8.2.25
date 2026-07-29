"""Validated configuration for the multi-camera detection runtime."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any


_PREFIX = "multi_camera."
_MISSING = object()


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, name: str) -> Any:
    key = _PREFIX + name
    if isinstance(config, Mapping):
        if key in config:
            value = config[key]
        else:
            value: Any = config
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    value = _MISSING
                    break
                value = value[part]
    else:
        getter = getattr(config, "get", None)
        if not callable(getter):
            raise TypeError("multi-camera config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise KeyError(f"Missing required configuration: {key}")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(number)


def _finite_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return number


def _strict_boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _timestamp_format(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    normalized = value.strip()
    if any(character in normalized for character in ("\x00", "\r", "\n", "/", "\\")):
        raise ValueError(f"{name} contains unsafe characters")
    datetime.now().strftime(normalized)
    return normalized


def _extension(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a file extension")
    normalized = value.strip().lower()
    if (
        len(normalized) < 2
        or not normalized.startswith(".")
        or not normalized[1:].isalnum()
    ):
        raise ValueError(f"{name} must be a safe file extension")
    return normalized


@dataclass(frozen=True, slots=True)
class MultiCameraSettings:
    conf_threshold: float
    iou_threshold: float
    frame_skip: int
    sync_mode: bool
    max_sources: int
    fps_target: float
    open_retry_attempts: int
    open_retry_initial_delay_seconds: float
    open_retry_max_delay_seconds: float
    reconnect_interval_seconds: float
    capture_success_sleep_seconds: float
    capture_join_timeout_seconds: float
    continuous_idle_wait_seconds: float
    preview_wait_ms: int
    output_timestamp_format: str
    output_image_extension: str

    @classmethod
    def from_config(cls, config: Any = None) -> "MultiCameraSettings":
        source = _source(config)
        initial_delay = _finite_number(
            _read(source, "capture_open_retry_initial_delay_sec"),
            _PREFIX + "capture_open_retry_initial_delay_sec",
            minimum=0.0,
        )
        maximum_delay = _finite_number(
            _read(source, "capture_open_retry_max_delay_sec"),
            _PREFIX + "capture_open_retry_max_delay_sec",
            minimum=0.0,
        )
        if maximum_delay < initial_delay:
            raise ValueError(
                "multi_camera.capture_open_retry_max_delay_sec must be greater "
                "than or equal to the initial delay"
            )
        return cls(
            conf_threshold=_finite_number(
                _read(source, "conf_threshold"),
                _PREFIX + "conf_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            iou_threshold=_finite_number(
                _read(source, "iou_threshold"),
                _PREFIX + "iou_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            frame_skip=_nonnegative_integer(
                _read(source, "frame_skip"),
                _PREFIX + "frame_skip",
            ),
            sync_mode=_strict_boolean(
                _read(source, "sync_mode"),
                _PREFIX + "sync_mode",
            ),
            max_sources=_positive_integer(
                _read(source, "max_sources"),
                _PREFIX + "max_sources",
            ),
            fps_target=_finite_number(
                _read(source, "fps_target"),
                _PREFIX + "fps_target",
                minimum=0.001,
            ),
            open_retry_attempts=_positive_integer(
                _read(source, "capture_open_retry_attempts"),
                _PREFIX + "capture_open_retry_attempts",
            ),
            open_retry_initial_delay_seconds=initial_delay,
            open_retry_max_delay_seconds=maximum_delay,
            reconnect_interval_seconds=_finite_number(
                _read(source, "capture_reconnect_interval_sec"),
                _PREFIX + "capture_reconnect_interval_sec",
                minimum=0.0,
            ),
            capture_success_sleep_seconds=_finite_number(
                _read(source, "capture_success_sleep_sec"),
                _PREFIX + "capture_success_sleep_sec",
                minimum=0.0,
            ),
            capture_join_timeout_seconds=(
                _positive_integer(
                    _read(source, "thread_stop_timeout_ms"),
                    _PREFIX + "thread_stop_timeout_ms",
                )
                / 1000.0
            ),
            continuous_idle_wait_seconds=_finite_number(
                _read(source, "idle_wait_sec"),
                _PREFIX + "idle_wait_sec",
                minimum=0.0,
            ),
            preview_wait_ms=_positive_integer(
                _read(source, "preview_wait_ms"),
                _PREFIX + "preview_wait_ms",
            ),
            output_timestamp_format=_timestamp_format(
                _read(source, "output_timestamp_format"),
                _PREFIX + "output_timestamp_format",
            ),
            output_image_extension=_extension(
                _read(source, "output_image_extension"),
                _PREFIX + "output_image_extension",
            ),
        )


__all__ = ["MultiCameraSettings"]
