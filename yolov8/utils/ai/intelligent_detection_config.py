"""Validated settings for intelligent detection analytics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "intelligent_detection_analyzer"
_MISSING = object()


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, name: str) -> Any:
    key = f"{CONFIG_PREFIX}.{name}"
    source = _source(config)
    if isinstance(source, Mapping):
        if key in source:
            value = source[key]
        else:
            value: Any = source
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    value = _MISSING
                    break
                value = value[part]
    else:
        getter = getattr(source, "get", None)
        if not callable(getter):
            raise TypeError("Intelligent detection config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing intelligent detection config: {key}")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be a finite number")
    return normalized


def _positive_number(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if normalized <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return normalized


def _ratio(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def _percentage(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if not 0 <= normalized <= 100:
        raise ValueError(f"{name} must be between 0 and 100")
    return normalized


def _positive_integer(value: Any, name: str) -> int:
    normalized = _positive_number(value, name)
    if not normalized.is_integer():
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _confidence_bins(value: Any) -> tuple[float, ...]:
    name = f"{CONFIG_PREFIX}.confidence_bins"
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of six values")
    bins = tuple(_finite_number(item, name) for item in value)
    if len(bins) != 6 or bins[0] != 0.0 or bins[-1] != 1.0:
        raise ValueError(f"{name} must contain six values from 0 to 1")
    if any(left >= right for left, right in zip(bins, bins[1:])):
        raise ValueError(f"{name} values must be strictly increasing")
    return bins


@dataclass(frozen=True, slots=True)
class IntelligentDetectionSettings:
    confidence_bins: tuple[float, ...]
    low_confidence_threshold: float
    confidence_anomaly_zscore: float
    bbox_anomaly_zscore: float
    class_imbalance_threshold: float
    low_confidence_ratio_threshold: float
    cluster_min_detections: int
    cluster_relative_std_threshold: float
    burst_min_detections: int
    burst_class_percentage_threshold: float
    burst_confidence_threshold: float
    unusual_class_percentage_threshold: float
    temporal_bin_count: int
    temporal_trend_ratio_threshold: float

    @classmethod
    def from_config(cls, config: Any = None) -> "IntelligentDetectionSettings":
        prefix = CONFIG_PREFIX
        return cls(
            confidence_bins=_confidence_bins(_read(config, "confidence_bins")),
            low_confidence_threshold=_ratio(
                _read(config, "low_confidence_threshold"),
                f"{prefix}.low_confidence_threshold",
            ),
            confidence_anomaly_zscore=_positive_number(
                _read(config, "confidence_anomaly_zscore"),
                f"{prefix}.confidence_anomaly_zscore",
            ),
            bbox_anomaly_zscore=_positive_number(
                _read(config, "bbox_anomaly_zscore"),
                f"{prefix}.bbox_anomaly_zscore",
            ),
            class_imbalance_threshold=_ratio(
                _read(config, "class_imbalance_threshold"),
                f"{prefix}.class_imbalance_threshold",
            ),
            low_confidence_ratio_threshold=_ratio(
                _read(config, "low_confidence_ratio_threshold"),
                f"{prefix}.low_confidence_ratio_threshold",
            ),
            cluster_min_detections=_positive_integer(
                _read(config, "cluster_min_detections"),
                f"{prefix}.cluster_min_detections",
            ),
            cluster_relative_std_threshold=_ratio(
                _read(config, "cluster_relative_std_threshold"),
                f"{prefix}.cluster_relative_std_threshold",
            ),
            burst_min_detections=_positive_integer(
                _read(config, "burst_min_detections"),
                f"{prefix}.burst_min_detections",
            ),
            burst_class_percentage_threshold=_percentage(
                _read(config, "burst_class_percentage_threshold"),
                f"{prefix}.burst_class_percentage_threshold",
            ),
            burst_confidence_threshold=_ratio(
                _read(config, "burst_confidence_threshold"),
                f"{prefix}.burst_confidence_threshold",
            ),
            unusual_class_percentage_threshold=_percentage(
                _read(config, "unusual_class_percentage_threshold"),
                f"{prefix}.unusual_class_percentage_threshold",
            ),
            temporal_bin_count=_positive_integer(
                _read(config, "temporal_bin_count"),
                f"{prefix}.temporal_bin_count",
            ),
            temporal_trend_ratio_threshold=_ratio(
                _read(config, "temporal_trend_ratio_threshold"),
                f"{prefix}.temporal_trend_ratio_threshold",
            ),
        )


__all__ = ["CONFIG_PREFIX", "IntelligentDetectionSettings"]
