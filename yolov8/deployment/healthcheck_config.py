"""Validated settings for deployment health probes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from yolov8.utils.system.runtime_defaults import config_get


def _finite_float(
    value: Any,
    default: float,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed < minimum:
        return default
    if maximum is not None and parsed > maximum:
        return default
    return parsed


def _nonnegative_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if parsed < 0 or isinstance(value, float) and not value.is_integer():
        return default
    return parsed


def _strict_bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _first_value(config: Any, *keys: str) -> Any:
    for key in keys:
        value = config_get(config, key)
        if value is not None:
            return value
    return None


@dataclass(frozen=True)
class HealthCheckConfig:
    gpu_memory_threshold_gb: float = 1.0
    memory_usage_threshold_pct: float = 90.0
    gpu_device_index: int = 0
    require_ready_model: bool = True


def resolve_healthcheck_config(config: Any) -> HealthCheckConfig:
    defaults = HealthCheckConfig()
    gpu_threshold = _first_value(
        config,
        "api.health.gpu_memory_threshold_gb",
        "api.oom_memory_threshold_gb",
        "api.model_service.oom_memory_threshold_gb",
    )
    memory_threshold = _first_value(
        config,
        "api.health.memory_usage_threshold_pct",
        "api.memory_usage_threshold_pct",
    )
    return HealthCheckConfig(
        gpu_memory_threshold_gb=_finite_float(
            gpu_threshold,
            defaults.gpu_memory_threshold_gb,
            minimum=0.0,
        ),
        memory_usage_threshold_pct=_finite_float(
            memory_threshold,
            defaults.memory_usage_threshold_pct,
            minimum=0.0,
            maximum=100.0,
        ),
        gpu_device_index=_nonnegative_int(
            config_get(config, "api.health.gpu_device_index"),
            defaults.gpu_device_index,
        ),
        require_ready_model=_strict_bool(
            config_get(config, "api.health.require_ready_model"),
            defaults.require_ready_model,
        ),
    )


__all__ = ["HealthCheckConfig", "resolve_healthcheck_config"]
