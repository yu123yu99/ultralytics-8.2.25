"""Validated configuration for dataset statistics analysis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


_MISSING = object()
_PREFIX = "data_pipeline.dataset_statistics."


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


def _value(config: Any, fallback: Any, key: str, default: Any) -> Any:
    value = _read(config, key)
    if value is not _MISSING and value is not None:
        return value
    value = _read(fallback, key)
    return value if value is not _MISSING and value is not None else default


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a boolean") from exc
        if math.isfinite(number) and number in {0.0, 1.0}:
            return bool(number)
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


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


def _unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be in (0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be in (0, 1]") from exc
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return number


def _figure_size(value: Any, name: str) -> tuple[float, float]:
    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or len(value) != 2
    ):
        raise ValueError(f"{name} must contain width and height")
    dimensions: list[float] = []
    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} dimensions must be positive") from exc
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{name} dimensions must be positive")
        dimensions.append(number)
    return dimensions[0], dimensions[1]


@dataclass(frozen=True, slots=True)
class DatasetStatisticsSettings:
    recursive: bool
    small_object_area_threshold: float
    max_reported_issues: int
    max_workers: int
    chart_dpi: int
    aspect_ratio_bins: int
    class_chart_size: tuple[float, float]
    image_size_chart_size: tuple[float, float]
    aspect_ratio_chart_size: tuple[float, float]

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetStatisticsSettings":
        from yolov8.utils.config import get_config_manager

        fallback = get_config_manager()
        source = fallback if config is None else config
        return cls(
            recursive=_boolean(
                _value(source, fallback, _PREFIX + "recursive", True),
                _PREFIX + "recursive",
            ),
            small_object_area_threshold=_unit_float(
                _value(
                    source,
                    fallback,
                    _PREFIX + "small_object_area_threshold",
                    0.01,
                ),
                _PREFIX + "small_object_area_threshold",
            ),
            max_reported_issues=_positive_integer(
                _value(source, fallback, _PREFIX + "max_reported_issues", 100),
                _PREFIX + "max_reported_issues",
            ),
            max_workers=_positive_integer(
                _value(source, fallback, _PREFIX + "max_workers", 4),
                _PREFIX + "max_workers",
            ),
            chart_dpi=_positive_integer(
                _value(source, fallback, _PREFIX + "chart_dpi", 150),
                _PREFIX + "chart_dpi",
            ),
            aspect_ratio_bins=_positive_integer(
                _value(source, fallback, _PREFIX + "aspect_ratio_bins", 30),
                _PREFIX + "aspect_ratio_bins",
            ),
            class_chart_size=_figure_size(
                _value(source, fallback, _PREFIX + "class_chart_size", [12, 6]),
                _PREFIX + "class_chart_size",
            ),
            image_size_chart_size=_figure_size(
                _value(
                    source,
                    fallback,
                    _PREFIX + "image_size_chart_size",
                    [10, 6],
                ),
                _PREFIX + "image_size_chart_size",
            ),
            aspect_ratio_chart_size=_figure_size(
                _value(
                    source,
                    fallback,
                    _PREFIX + "aspect_ratio_chart_size",
                    [10, 6],
                ),
                _PREFIX + "aspect_ratio_chart_size",
            ),
        )


__all__ = ["DatasetStatisticsSettings"]
