"""Validated configuration for automatic augmentation recommendations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "auto_augmentation_selector"
_MISSING = object()
_SAMPLE_METHODS = frozenset({"random", "stratified"})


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
            raise TypeError("Auto-augmentation selector config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing auto-augmentation selector config: {key}")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_integer(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _nonnegative_integer(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer() or number < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(number)


def _probability(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def _percentage(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if not 0.0 <= number <= 100.0:
        raise ValueError(f"{name} must be in [0, 100]")
    return number


def _positive_number(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be boolean")


def _sample_method(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be one of {sorted(_SAMPLE_METHODS)}")
    normalized = value.strip().casefold()
    if normalized not in _SAMPLE_METHODS:
        raise ValueError(f"{name} must be one of {sorted(_SAMPLE_METHODS)}")
    return normalized


@dataclass(frozen=True, slots=True)
class AutoAugmentationSelectorSettings:
    sample_size: int
    sample_method: str
    parallel_quality_check: bool
    max_workers: int | None
    imbalance_ratio_threshold: float
    legacy_imbalance_score_threshold: float
    low_quality_score_threshold: float
    quality_issue_ratio_threshold: float
    class_balance_score: float
    quality_enhancement_score: float
    basic_augmentation_score: float
    weighted_sampling: bool
    brightness_delta: float
    contrast_delta: float
    flip_probability: float
    rotation_degrees: float
    scale_delta: float

    @classmethod
    def from_config(cls, config: Any = None) -> "AutoAugmentationSelectorSettings":
        source = _source(config)
        max_workers = _nonnegative_integer(
            _read(source, "max_workers"),
            f"{CONFIG_PREFIX}.max_workers",
        )
        imbalance_ratio_threshold = _positive_number(
            _read(source, "imbalance_ratio_threshold"),
            f"{CONFIG_PREFIX}.imbalance_ratio_threshold",
        )
        if imbalance_ratio_threshold < 1.0:
            raise ValueError(
                f"{CONFIG_PREFIX}.imbalance_ratio_threshold cannot be below 1"
            )
        return cls(
            sample_size=_positive_integer(
                _read(source, "sample_size"),
                f"{CONFIG_PREFIX}.sample_size",
            ),
            sample_method=_sample_method(
                _read(source, "sample_method"),
                f"{CONFIG_PREFIX}.sample_method",
            ),
            parallel_quality_check=_boolean(
                _read(source, "parallel_quality_check"),
                f"{CONFIG_PREFIX}.parallel_quality_check",
            ),
            max_workers=max_workers or None,
            imbalance_ratio_threshold=imbalance_ratio_threshold,
            legacy_imbalance_score_threshold=_probability(
                _read(source, "legacy_imbalance_score_threshold"),
                f"{CONFIG_PREFIX}.legacy_imbalance_score_threshold",
            ),
            low_quality_score_threshold=_percentage(
                _read(source, "low_quality_score_threshold"),
                f"{CONFIG_PREFIX}.low_quality_score_threshold",
            ),
            quality_issue_ratio_threshold=_probability(
                _read(source, "quality_issue_ratio_threshold"),
                f"{CONFIG_PREFIX}.quality_issue_ratio_threshold",
            ),
            class_balance_score=_probability(
                _read(source, "class_balance_score"),
                f"{CONFIG_PREFIX}.class_balance_score",
            ),
            quality_enhancement_score=_probability(
                _read(source, "quality_enhancement_score"),
                f"{CONFIG_PREFIX}.quality_enhancement_score",
            ),
            basic_augmentation_score=_probability(
                _read(source, "basic_augmentation_score"),
                f"{CONFIG_PREFIX}.basic_augmentation_score",
            ),
            weighted_sampling=_boolean(
                _read(source, "weighted_sampling"),
                f"{CONFIG_PREFIX}.weighted_sampling",
            ),
            brightness_delta=_probability(
                _read(source, "brightness_delta"),
                f"{CONFIG_PREFIX}.brightness_delta",
            ),
            contrast_delta=_probability(
                _read(source, "contrast_delta"),
                f"{CONFIG_PREFIX}.contrast_delta",
            ),
            flip_probability=_probability(
                _read(source, "flip_probability"),
                f"{CONFIG_PREFIX}.flip_probability",
            ),
            rotation_degrees=_percentage(
                _read(source, "rotation_degrees"),
                f"{CONFIG_PREFIX}.rotation_degrees",
            ),
            scale_delta=_probability(
                _read(source, "scale_delta"),
                f"{CONFIG_PREFIX}.scale_delta",
            ),
        )


__all__ = [
    "CONFIG_PREFIX",
    "AutoAugmentationSelectorSettings",
]
