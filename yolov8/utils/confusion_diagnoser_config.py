"""Configuration contract for model confusion diagnostics."""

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


def _unit_float(value: Any, key: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number in [0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a finite number in [0, 1]") from exc
    lower_valid = number >= 0 if allow_zero else number > 0
    if not math.isfinite(number) or not lower_valid or number > 1:
        bracket = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{key} must be a finite number in {bracket}")
    return number


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _non_empty_string(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class ConfusionDiagnoserSettings:
    match_iou_threshold: float
    confidence_threshold: float
    agreement_f1_threshold: float
    confidence_shift_threshold: float
    max_history_records: int
    device: str
    imgsz: int

    @classmethod
    def from_config(cls, config: Any) -> "ConfusionDiagnoserSettings":
        prefix = "confusion_diagnoser"
        return cls(
            match_iou_threshold=_unit_float(
                _required(config, f"{prefix}.match_iou_threshold"),
                "match_iou_threshold",
                allow_zero=False,
            ),
            confidence_threshold=_unit_float(
                _required(config, f"{prefix}.confidence_threshold"),
                "confidence_threshold",
                allow_zero=True,
            ),
            agreement_f1_threshold=_unit_float(
                _required(config, f"{prefix}.agreement_f1_threshold"),
                "agreement_f1_threshold",
                allow_zero=False,
            ),
            confidence_shift_threshold=_unit_float(
                _required(config, f"{prefix}.confidence_shift_threshold"),
                "confidence_shift_threshold",
                allow_zero=True,
            ),
            max_history_records=_positive_int(
                _required(config, f"{prefix}.max_history_records"),
                "max_history_records",
            ),
            device=_non_empty_string(
                _required(config, f"{prefix}.device"),
                "device",
            ),
            imgsz=_positive_int(
                _required(config, f"{prefix}.imgsz"),
                "imgsz",
            ),
        )


def load_confusion_diagnoser_settings(config: Any = None) -> ConfusionDiagnoserSettings:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
    return ConfusionDiagnoserSettings.from_config(config)


__all__ = ["ConfusionDiagnoserSettings", "load_confusion_diagnoser_settings"]
