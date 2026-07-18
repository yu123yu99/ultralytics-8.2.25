"""Validated settings for detection history analytics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _required(config: Any, key: str) -> Any:
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"检测分析配置缺失: {key}")
    return value


def _positive_int(config: Any, key: str) -> int:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"检测分析配置必须为正整数: {key}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"检测分析配置必须为正整数: {key}") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"检测分析配置必须为有限正整数: {key}")
    return int(numeric)


def _finite_float(config: Any, key: str) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"检测分析配置必须为有限数值: {key}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"检测分析配置必须为有限数值: {key}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"检测分析配置必须为有限数值: {key}")
    return numeric


def _strict_bool(config: Any, key: str) -> bool:
    value = _required(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"检测分析配置必须为布尔值: {key}")
    return value


def _path_value(config: Any, key: str) -> str:
    value = str(_required(config, key)).strip()
    if not value or Path(value).name in {"", ".", ".."}:
        raise ValueError(f"检测分析路径配置无效: {key}")
    return value


@dataclass(frozen=True)
class DetectionAnalyticsSettings:
    history_file: str
    report_directory: str
    max_history_records: int
    max_trend_periods: int
    confidence_medium_threshold: float
    confidence_high_threshold: float
    anomaly_modified_zscore_threshold: float
    min_anomaly_periods: int
    auto_save: bool

    @classmethod
    def from_config(cls, config: Any) -> "DetectionAnalyticsSettings":
        prefix = "detection_analytics"
        medium = _finite_float(config, f"{prefix}.confidence_medium_threshold")
        high = _finite_float(config, f"{prefix}.confidence_high_threshold")
        if not 0 <= medium < high <= 1:
            raise ValueError("检测分析置信度阈值必须满足 0 <= medium < high <= 1")
        anomaly_threshold = _finite_float(
            config, f"{prefix}.anomaly_modified_zscore_threshold"
        )
        if anomaly_threshold <= 0:
            raise ValueError("检测分析异常分数阈值必须大于 0")
        min_periods = _positive_int(config, f"{prefix}.min_anomaly_periods")
        if min_periods < 3:
            raise ValueError("检测分析异常检测至少需要 3 个周期")
        return cls(
            history_file=_path_value(config, f"{prefix}.history_file"),
            report_directory=_path_value(config, f"{prefix}.report_directory"),
            max_history_records=_positive_int(
                config, f"{prefix}.max_history_records"
            ),
            max_trend_periods=_positive_int(config, f"{prefix}.max_trend_periods"),
            confidence_medium_threshold=medium,
            confidence_high_threshold=high,
            anomaly_modified_zscore_threshold=anomaly_threshold,
            min_anomaly_periods=min_periods,
            auto_save=_strict_bool(config, f"{prefix}.auto_save"),
        )


__all__ = ["DetectionAnalyticsSettings"]
