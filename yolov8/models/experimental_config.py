"""Validated settings for legacy model compatibility helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "model_experimental"
SUPPORTED_MODEL_FAMILIES = frozenset(
    {"yolov5", "yolov7", "yolov8", "yolov9"}
)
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
            raise TypeError("Experimental model config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing experimental model config: {key}")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if (
        not math.isfinite(normalized)
        or normalized <= 0
        or not normalized.is_integer()
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _bounded_number(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized) or normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return normalized


def _positive_number(value: Any, name: str) -> float:
    normalized = _bounded_number(value, name, minimum=0.0)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


@dataclass(frozen=True, slots=True)
class ExperimentalModelSettings:
    default_model_family: str
    legacy_default_stride: float
    nms_max_detections: int
    nms_iou_threshold: float
    nms_score_threshold: float
    nms_max_wh: float
    default_num_classes: int

    @classmethod
    def from_config(cls, config: Any = None) -> "ExperimentalModelSettings":
        family = str(_read(config, "default_model_family")).strip().lower()
        if family not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(
                "model_experimental.default_model_family must be one of "
                f"{sorted(SUPPORTED_MODEL_FAMILIES)}"
            )
        return cls(
            default_model_family=family,
            legacy_default_stride=_positive_number(
                _read(config, "legacy_default_stride"),
                "model_experimental.legacy_default_stride",
            ),
            nms_max_detections=_positive_integer(
                _read(config, "nms_max_detections"),
                "model_experimental.nms_max_detections",
            ),
            nms_iou_threshold=_bounded_number(
                _read(config, "nms_iou_threshold"),
                "model_experimental.nms_iou_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            nms_score_threshold=_bounded_number(
                _read(config, "nms_score_threshold"),
                "model_experimental.nms_score_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            nms_max_wh=_bounded_number(
                _read(config, "nms_max_wh"),
                "model_experimental.nms_max_wh",
                minimum=0.0,
            ),
            default_num_classes=_positive_integer(
                _read(config, "default_num_classes"),
                "model_experimental.default_num_classes",
            ),
        )


__all__ = [
    "CONFIG_PREFIX",
    "ExperimentalModelSettings",
    "SUPPORTED_MODEL_FAMILIES",
]
