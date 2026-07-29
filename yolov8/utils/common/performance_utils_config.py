"""Configuration for common performance utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "performance_utils"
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
            raise TypeError("Performance utility config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing performance utility config: {key}")
    return value


def _integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return value


@dataclass(frozen=True, slots=True)
class PerformanceUtilitySettings:
    parallel_workers: int
    batch_size: int
    batch_workers: int
    clear_cache_every: int
    progressive_cache_size: int

    @classmethod
    def from_config(cls, config: Any = None) -> "PerformanceUtilitySettings":
        source = _source(config)
        return cls(
            parallel_workers=_integer(
                _read(source, "parallel_workers"),
                f"{CONFIG_PREFIX}.parallel_workers",
                allow_zero=True,
            ),
            batch_size=_integer(
                _read(source, "batch_size"),
                f"{CONFIG_PREFIX}.batch_size",
            ),
            batch_workers=_integer(
                _read(source, "batch_workers"),
                f"{CONFIG_PREFIX}.batch_workers",
            ),
            clear_cache_every=_integer(
                _read(source, "clear_cache_every"),
                f"{CONFIG_PREFIX}.clear_cache_every",
            ),
            progressive_cache_size=_integer(
                _read(source, "progressive_cache_size"),
                f"{CONFIG_PREFIX}.progressive_cache_size",
            ),
        )


__all__ = ["CONFIG_PREFIX", "PerformanceUtilitySettings"]
