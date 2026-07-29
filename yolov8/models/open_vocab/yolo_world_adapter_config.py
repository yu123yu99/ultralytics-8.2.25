"""Validated configuration for the open-vocabulary detector."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.device_resolution import resolve_validation_device


CONFIG_PREFIX = "open_vocab_detector"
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
            raise TypeError("Open-vocabulary config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing open-vocabulary config: {key}")
    return value


def _non_empty_path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")
    return Path(value)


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


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number between 0 and 1") from exc
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return normalized


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _device(value: Any) -> str:
    name = f"{CONFIG_PREFIX}.device"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{name} must be a device string or integer")
    normalized = resolve_validation_device(value)
    if normalized in (None, ""):
        raise ValueError(f"{name} must not be empty")
    return str(normalized)


@dataclass(frozen=True, slots=True)
class OpenVocabSettings:
    world_weights: Path
    fallback_weights: Path
    max_prompts: int
    vlm_max_tokens: int
    allow_vlm_fallback: bool
    fallback_on_inference_error: bool
    confidence: float
    iou: float
    image_size: int
    device: str
    half: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "OpenVocabSettings":
        source = _source(config)
        return cls(
            world_weights=_non_empty_path(
                _read(source, "world_weights"),
                f"{CONFIG_PREFIX}.world_weights",
            ),
            fallback_weights=_non_empty_path(
                _read(source, "fallback_weights"),
                f"{CONFIG_PREFIX}.fallback_weights",
            ),
            max_prompts=_positive_integer(
                _read(source, "max_prompts"),
                f"{CONFIG_PREFIX}.max_prompts",
            ),
            vlm_max_tokens=_positive_integer(
                _read(source, "vlm_max_tokens"),
                f"{CONFIG_PREFIX}.vlm_max_tokens",
            ),
            allow_vlm_fallback=_boolean(
                _read(source, "allow_vlm_fallback"),
                f"{CONFIG_PREFIX}.allow_vlm_fallback",
            ),
            fallback_on_inference_error=_boolean(
                _read(source, "fallback_on_inference_error"),
                f"{CONFIG_PREFIX}.fallback_on_inference_error",
            ),
            confidence=_probability(
                _read(source, "confidence"),
                f"{CONFIG_PREFIX}.confidence",
            ),
            iou=_probability(
                _read(source, "iou"),
                f"{CONFIG_PREFIX}.iou",
            ),
            image_size=_positive_integer(
                _read(source, "image_size"),
                f"{CONFIG_PREFIX}.image_size",
            ),
            device=_device(_read(source, "device")),
            half=_boolean(
                _read(source, "half"),
                f"{CONFIG_PREFIX}.half",
            ),
        )


__all__ = ["CONFIG_PREFIX", "OpenVocabSettings"]
