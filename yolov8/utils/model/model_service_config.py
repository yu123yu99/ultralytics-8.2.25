"""Validated configuration contract for the shared model service."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_MISSING = object()


@dataclass(frozen=True)
class ModelServiceConfig:
    oom_memory_threshold_gb: float
    load_wait_timeout_sec: float
    loader_shutdown_timeout_sec: float
    warmup_enabled: bool
    max_name_length: int
    max_tags: int
    max_tag_length: int


def config_get(config: Any, key: str, default: Any = _MISSING) -> Any:
    """Read dotted configuration from ConfigManager-like objects or mappings."""
    if config is None:
        if default is _MISSING:
            raise ValueError(f"Missing model service configuration: {key}")
        return default

    getter = getattr(config, "get", None)
    value = _MISSING
    if callable(getter):
        try:
            value = getter(key, _MISSING)
        except TypeError:
            try:
                value = getter(key, default=_MISSING)
            except (TypeError, ValueError):
                value = _MISSING
        except (KeyError, ValueError):
            value = _MISSING

    if value is _MISSING and isinstance(config, Mapping):
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                current = _MISSING
                break
            current = current[part]
        value = current

    if value is _MISSING:
        if default is _MISSING:
            raise ValueError(f"Missing model service configuration: {key}")
        return default
    return value


def _positive_float(name: str, value: Any, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        resolved = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(resolved) or resolved < 0 or (resolved == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number")
    return resolved


def _positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if resolved < 0 or (resolved == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return resolved


def _strict_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def resolve_model_service_config(config: Any) -> ModelServiceConfig:
    """Resolve all model-service business settings from the shared config."""
    try:
        oom_threshold = config_get(config, "api.model_service.oom_memory_threshold_gb")
    except ValueError:
        oom_threshold = config_get(config, "api.oom_memory_threshold_gb")
    return ModelServiceConfig(
        oom_memory_threshold_gb=_positive_float(
            "api.model_service.oom_memory_threshold_gb",
            oom_threshold,
            allow_zero=True,
        ),
        load_wait_timeout_sec=_positive_float(
            "api.model_service.load_wait_timeout_sec",
            config_get(config, "api.model_service.load_wait_timeout_sec"),
        ),
        loader_shutdown_timeout_sec=_positive_float(
            "api.model_service.loader_shutdown_timeout_sec",
            config_get(config, "api.model_service.loader_shutdown_timeout_sec"),
            allow_zero=True,
        ),
        warmup_enabled=_strict_bool(
            "api.model_service.warmup_enabled",
            config_get(config, "api.model_service.warmup_enabled"),
        ),
        max_name_length=_positive_int(
            "api.model_service.max_name_length",
            config_get(config, "api.model_service.max_name_length"),
        ),
        max_tags=_positive_int(
            "api.model_service.max_tags",
            config_get(config, "api.model_service.max_tags"),
            allow_zero=True,
        ),
        max_tag_length=_positive_int(
            "api.model_service.max_tag_length",
            config_get(config, "api.model_service.max_tag_length"),
        ),
    )


__all__ = ["ModelServiceConfig", "config_get", "resolve_model_service_config"]
