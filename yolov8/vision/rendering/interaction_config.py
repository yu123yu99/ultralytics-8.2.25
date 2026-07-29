"""Validated settings for 3D interaction and picking."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "interaction_system"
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
            raise TypeError("Interaction config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing interaction config: {key}")
    return value


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return normalized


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


def _positive_integer(value: Any, name: str) -> int:
    normalized = _positive_number(value, name)
    if not normalized.is_integer():
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _vector3(value: Any, name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{name} must contain three finite numbers")
    return tuple(_finite_number(item, name) for item in value)


@dataclass(frozen=True, slots=True)
class InteractionSettings:
    ray_epsilon: float
    ground_parallel_epsilon: float
    ground_plane_z: float
    label_offset: tuple[float, float, float]
    max_measurements: int

    @classmethod
    def from_config(cls, config: Any = None) -> "InteractionSettings":
        source = _source(config)
        return cls(
            ray_epsilon=_positive_number(
                _read(source, "ray_epsilon"),
                f"{CONFIG_PREFIX}.ray_epsilon",
            ),
            ground_parallel_epsilon=_positive_number(
                _read(source, "ground_parallel_epsilon"),
                f"{CONFIG_PREFIX}.ground_parallel_epsilon",
            ),
            ground_plane_z=_finite_number(
                _read(source, "ground_plane_z"),
                f"{CONFIG_PREFIX}.ground_plane_z",
            ),
            label_offset=_vector3(
                _read(source, "label_offset"),
                f"{CONFIG_PREFIX}.label_offset",
            ),
            max_measurements=_positive_integer(
                _read(source, "max_measurements"),
                f"{CONFIG_PREFIX}.max_measurements",
            ),
        )


__all__ = ["CONFIG_PREFIX", "InteractionSettings"]
