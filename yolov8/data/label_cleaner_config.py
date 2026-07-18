"""Strict configuration contract for dataset label auditing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


_MISSING = object()


def _required(config: Any, key: str) -> Any:
    try:
        value = config.get(key, _MISSING)
    except TypeError:
        value = config.get(key, default=_MISSING)
    if value is _MISSING:
        raise KeyError(f"Missing required configuration value: {key}")
    return value


def _non_empty_string(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _unit_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{key} must be between 0 and 1")
    return number


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


@dataclass(frozen=True)
class LabelCleanerSettings:
    device: str
    confidence_threshold: float
    iou_shift_threshold: float
    missing_iou_threshold: float
    class_match_iou_threshold: float
    shutdown_timeout_ms: int

    @classmethod
    def from_config(cls, config: Any) -> "LabelCleanerSettings":
        prefix = "label_cleaner"
        return cls(
            device=_non_empty_string(
                _required(config, f"{prefix}.device"),
                "device",
            ),
            confidence_threshold=_unit_float(
                _required(config, f"{prefix}.confidence_threshold"),
                "confidence_threshold",
            ),
            iou_shift_threshold=_unit_float(
                _required(config, f"{prefix}.iou_shift_threshold"),
                "iou_shift_threshold",
            ),
            missing_iou_threshold=_unit_float(
                _required(config, f"{prefix}.missing_iou_threshold"),
                "missing_iou_threshold",
            ),
            class_match_iou_threshold=_unit_float(
                _required(config, f"{prefix}.class_match_iou_threshold"),
                "class_match_iou_threshold",
            ),
            shutdown_timeout_ms=_positive_int(
                _required(config, f"{prefix}.shutdown_timeout_ms"),
                "shutdown_timeout_ms",
            ),
        )


def load_label_cleaner_settings(config: Any = None) -> LabelCleanerSettings:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
    return LabelCleanerSettings.from_config(config)


__all__ = ["LabelCleanerSettings", "load_label_cleaner_settings"]
