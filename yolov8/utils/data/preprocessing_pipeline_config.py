"""Validated configuration for the configurable preprocessing pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


_MISSING = object()
_PREFIX = "data_pipeline.preprocessing_pipeline."
_INTERPOLATIONS = {"nearest", "linear", "cubic", "area", "lanczos4"}


def _read(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        if key in config:
            return config[key]
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current
    getter = getattr(config, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, default=_MISSING)
    except TypeError:
        return getter(key, _MISSING)


def _required(config: Any, fallback: Any, key: str) -> Any:
    value = _read(config, key)
    if value is not _MISSING and value is not None:
        return value
    value = _read(fallback, key)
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


def _odd_integer(value: Any, name: str) -> int:
    number = _positive_integer(value, name)
    if number % 2 == 0:
        raise ValueError(f"{name} must be odd")
    return number


def _finite_float(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        qualifier = "positive " if positive else ""
        raise ValueError(f"{name} must be a {qualifier}finite number")
    return number


def _nonnegative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _number_vector(value: Any, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a non-empty number sequence")
    vector = tuple(_finite_float(item, name) for item in value)
    if not vector:
        raise ValueError(f"{name} must be a non-empty number sequence")
    return vector


def _kernel(value: Any, name: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a square matrix")
    rows = tuple(_number_vector(row, name) for row in value)
    if not rows or len(rows) % 2 == 0 or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{name} must be an odd square matrix")
    return rows


def _path_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path")
    path = value.strip()
    if any(character in path for character in ("\x00", "\r", "\n")):
        raise ValueError(f"{name} contains unsafe control characters")
    return path


def _interpolation(value: Any, name: str) -> str:
    interpolation = str(value).strip().casefold()
    if interpolation not in _INTERPOLATIONS:
        raise ValueError(
            f"{name} must be one of {', '.join(sorted(_INTERPOLATIONS))}"
        )
    return interpolation


@dataclass(frozen=True, slots=True)
class PreprocessingPipelineSettings:
    cache_directory: str
    cache_ttl_seconds: float
    max_cache_entries: int
    max_cache_bytes: int
    cleanup_interval_writes: int
    max_steps: int
    resize_width: int
    resize_height: int
    resize_interpolation: str
    normalize_mean: tuple[float, ...]
    normalize_std: tuple[float, ...]
    normalize_scale: float
    blur_kernel_size: int
    sharpen_kernel: tuple[tuple[float, ...], ...]
    brightness_factor: float
    brightness_offset_scale: float
    contrast_factor: float
    rotation_angle_degrees: float
    rotation_scale: float

    @classmethod
    def from_config(cls, config: Any = None) -> "PreprocessingPipelineSettings":
        from yolov8.utils.config import get_config_manager

        fallback = get_config_manager()
        source = fallback if config is None else config

        def value(name: str) -> Any:
            return _required(source, fallback, _PREFIX + name)

        normalize_std = _number_vector(
            value("normalize_std"),
            _PREFIX + "normalize_std",
        )
        if any(item == 0 for item in normalize_std):
            raise ValueError(f"{_PREFIX}normalize_std must not contain zero")

        return cls(
            cache_directory=_path_text(
                value("cache_directory"),
                _PREFIX + "cache_directory",
            ),
            cache_ttl_seconds=_finite_float(
                value("cache_ttl_seconds"),
                _PREFIX + "cache_ttl_seconds",
                positive=True,
            ),
            max_cache_entries=_positive_integer(
                value("max_cache_entries"),
                _PREFIX + "max_cache_entries",
            ),
            max_cache_bytes=_positive_integer(
                value("max_cache_bytes"),
                _PREFIX + "max_cache_bytes",
            ),
            cleanup_interval_writes=_positive_integer(
                value("cleanup_interval_writes"),
                _PREFIX + "cleanup_interval_writes",
            ),
            max_steps=_positive_integer(value("max_steps"), _PREFIX + "max_steps"),
            resize_width=_positive_integer(
                value("resize_width"),
                _PREFIX + "resize_width",
            ),
            resize_height=_positive_integer(
                value("resize_height"),
                _PREFIX + "resize_height",
            ),
            resize_interpolation=_interpolation(
                value("resize_interpolation"),
                _PREFIX + "resize_interpolation",
            ),
            normalize_mean=_number_vector(
                value("normalize_mean"),
                _PREFIX + "normalize_mean",
            ),
            normalize_std=normalize_std,
            normalize_scale=_finite_float(
                value("normalize_scale"),
                _PREFIX + "normalize_scale",
                positive=True,
            ),
            blur_kernel_size=_odd_integer(
                value("blur_kernel_size"),
                _PREFIX + "blur_kernel_size",
            ),
            sharpen_kernel=_kernel(
                value("sharpen_kernel"),
                _PREFIX + "sharpen_kernel",
            ),
            brightness_factor=_nonnegative_float(
                value("brightness_factor"),
                _PREFIX + "brightness_factor",
            ),
            brightness_offset_scale=_finite_float(
                value("brightness_offset_scale"),
                _PREFIX + "brightness_offset_scale",
                positive=True,
            ),
            contrast_factor=_nonnegative_float(
                value("contrast_factor"),
                _PREFIX + "contrast_factor",
            ),
            rotation_angle_degrees=_finite_float(
                value("rotation_angle_degrees"),
                _PREFIX + "rotation_angle_degrees",
            ),
            rotation_scale=_finite_float(
                value("rotation_scale"),
                _PREFIX + "rotation_scale",
                positive=True,
            ),
        )


__all__ = ["PreprocessingPipelineSettings"]
