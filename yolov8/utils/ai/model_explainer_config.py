"""Validated configuration for model explainability workflows."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.device_resolution import canonicalize_runtime_device_key


CONFIG_PREFIX = "model_explainer"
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
            raise TypeError("Model explainer config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing model explainer config: {key}")
    return value


def _non_empty_path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")
    return Path(value)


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


def _probability(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def _positive_number(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if normalized <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return normalized


def _positive_integer(value: Any, name: str) -> int:
    normalized = _positive_number(value, name)
    if not normalized.is_integer():
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _odd_non_negative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be zero or a positive odd integer")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be zero or a positive odd integer") from exc
    if (
        not math.isfinite(normalized)
        or normalized < 0
        or not normalized.is_integer()
        or (normalized > 0 and int(normalized) % 2 == 0)
    ):
        raise ValueError(f"{name} must be zero or a positive odd integer")
    return int(normalized)


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _device(value: Any) -> str:
    name = f"{CONFIG_PREFIX}.device"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{name} must be a device string or integer")
    normalized = canonicalize_runtime_device_key(value)
    if normalized in (None, ""):
        raise ValueError(f"{name} must not be empty")
    return str(normalized)


@dataclass(frozen=True, slots=True)
class ModelExplainerSettings:
    output_dir: Path
    image_size: int
    device: str
    confidence: float
    iou: float
    gradcam_alpha: float
    attention_alpha: float
    attention_blur_kernel: int
    attention_sigma_scale: float
    medium_confidence_threshold: float
    low_uncertainty_threshold: float
    fallback_to_detection_heatmap: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "ModelExplainerSettings":
        source = _source(config)
        settings = cls(
            output_dir=_non_empty_path(
                _read(source, "output_dir"),
                f"{CONFIG_PREFIX}.output_dir",
            ),
            image_size=_positive_integer(
                _read(source, "image_size"),
                f"{CONFIG_PREFIX}.image_size",
            ),
            device=_device(_read(source, "device")),
            confidence=_probability(
                _read(source, "confidence"),
                f"{CONFIG_PREFIX}.confidence",
            ),
            iou=_probability(
                _read(source, "iou"),
                f"{CONFIG_PREFIX}.iou",
            ),
            gradcam_alpha=_probability(
                _read(source, "gradcam_alpha"),
                f"{CONFIG_PREFIX}.gradcam_alpha",
            ),
            attention_alpha=_probability(
                _read(source, "attention_alpha"),
                f"{CONFIG_PREFIX}.attention_alpha",
            ),
            attention_blur_kernel=_odd_non_negative_integer(
                _read(source, "attention_blur_kernel"),
                f"{CONFIG_PREFIX}.attention_blur_kernel",
            ),
            attention_sigma_scale=_positive_number(
                _read(source, "attention_sigma_scale"),
                f"{CONFIG_PREFIX}.attention_sigma_scale",
            ),
            medium_confidence_threshold=_probability(
                _read(source, "medium_confidence_threshold"),
                f"{CONFIG_PREFIX}.medium_confidence_threshold",
            ),
            low_uncertainty_threshold=_probability(
                _read(source, "low_uncertainty_threshold"),
                f"{CONFIG_PREFIX}.low_uncertainty_threshold",
            ),
            fallback_to_detection_heatmap=_boolean(
                _read(source, "fallback_to_detection_heatmap"),
                f"{CONFIG_PREFIX}.fallback_to_detection_heatmap",
            ),
        )
        if settings.medium_confidence_threshold > settings.low_uncertainty_threshold:
            raise ValueError(
                "model_explainer.medium_confidence_threshold must not exceed "
                "model_explainer.low_uncertainty_threshold"
            )
        return settings


__all__ = ["CONFIG_PREFIX", "ModelExplainerSettings"]
