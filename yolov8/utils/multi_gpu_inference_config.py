"""Strict configuration contract for multi-GPU inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


_MISSING = object()
_SUPPORTED_STRATEGIES = frozenset(
    {"round_robin", "least_loaded", "performance_based"}
)


def _required(config: Any, key: str) -> Any:
    try:
        value = config.get(key, _MISSING)
    except TypeError:
        value = config.get(key, default=_MISSING)
    if value is _MISSING:
        raise KeyError(f"Missing required configuration value: {key}")
    return value


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return number


def _unit_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{key} must be between 0 and 1")
    return number


def _non_negative_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _boolean(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def canonicalize_load_balancing(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("load_balancing must be a non-empty string")
    strategy = value.strip().lower()
    if strategy == "performance":
        strategy = "performance_based"
    if strategy not in _SUPPORTED_STRATEGIES:
        raise ValueError(f"unsupported load balancing strategy: {value}")
    return strategy


@dataclass(frozen=True)
class MultiGPUInferenceSettings:
    load_balancing: str
    enable_failover: bool
    health_check_interval_seconds: float
    prediction_timeout_seconds: float
    worker_queue_timeout_seconds: float
    shutdown_timeout_seconds: float
    max_retries: int
    gpu_error_threshold: int
    default_confidence: float
    default_iou: float

    @classmethod
    def from_config(cls, config: Any) -> "MultiGPUInferenceSettings":
        prefix = "multi_gpu_inference"
        return cls(
            load_balancing=canonicalize_load_balancing(
                _required(config, f"{prefix}.load_balancing")
            ),
            enable_failover=_boolean(
                _required(config, f"{prefix}.enable_failover"),
                "enable_failover",
            ),
            health_check_interval_seconds=_positive_float(
                _required(config, f"{prefix}.health_check_interval_seconds"),
                "health_check_interval_seconds",
            ),
            prediction_timeout_seconds=_positive_float(
                _required(config, f"{prefix}.prediction_timeout_seconds"),
                "prediction_timeout_seconds",
            ),
            worker_queue_timeout_seconds=_positive_float(
                _required(config, f"{prefix}.worker_queue_timeout_seconds"),
                "worker_queue_timeout_seconds",
            ),
            shutdown_timeout_seconds=_positive_float(
                _required(config, f"{prefix}.shutdown_timeout_seconds"),
                "shutdown_timeout_seconds",
            ),
            max_retries=_non_negative_int(
                _required(config, f"{prefix}.max_retries"),
                "max_retries",
            ),
            gpu_error_threshold=_positive_int(
                _required(config, f"{prefix}.gpu_error_threshold"),
                "gpu_error_threshold",
            ),
            default_confidence=_unit_float(
                _required(config, f"{prefix}.default_confidence"),
                "default_confidence",
            ),
            default_iou=_unit_float(
                _required(config, f"{prefix}.default_iou"),
                "default_iou",
            ),
        )


def load_multi_gpu_inference_settings(config: Any = None) -> MultiGPUInferenceSettings:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
    return MultiGPUInferenceSettings.from_config(config)


__all__ = [
    "MultiGPUInferenceSettings",
    "canonicalize_load_balancing",
    "load_multi_gpu_inference_settings",
]
