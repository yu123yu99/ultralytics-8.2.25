"""Validated configuration for the common task scheduler."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "task_scheduler"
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
            raise TypeError("Task scheduler config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing task scheduler config: {key}")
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


def _non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a non-negative finite number") from exc
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return normalized


@dataclass(frozen=True, slots=True)
class TaskSchedulerSettings:
    default_max_workers: int
    default_max_queue_size: int
    scheduler_poll_interval_seconds: float
    worker_poll_interval_seconds: float
    shutdown_timeout_seconds: float
    default_retry_delay_seconds: float
    history_retention_multiplier: int

    @classmethod
    def from_config(cls, config: Any = None) -> "TaskSchedulerSettings":
        return cls(
            default_max_workers=_positive_integer(
                _read(config, "default_max_workers"),
                "task_scheduler.default_max_workers",
            ),
            default_max_queue_size=_positive_integer(
                _read(config, "default_max_queue_size"),
                "task_scheduler.default_max_queue_size",
            ),
            scheduler_poll_interval_seconds=_non_negative_number(
                _read(config, "scheduler_poll_interval_seconds"),
                "task_scheduler.scheduler_poll_interval_seconds",
            ),
            worker_poll_interval_seconds=_non_negative_number(
                _read(config, "worker_poll_interval_seconds"),
                "task_scheduler.worker_poll_interval_seconds",
            ),
            shutdown_timeout_seconds=_non_negative_number(
                _read(config, "shutdown_timeout_seconds"),
                "task_scheduler.shutdown_timeout_seconds",
            ),
            default_retry_delay_seconds=_non_negative_number(
                _read(config, "default_retry_delay_seconds"),
                "task_scheduler.default_retry_delay_seconds",
            ),
            history_retention_multiplier=_positive_integer(
                _read(config, "history_retention_multiplier"),
                "task_scheduler.history_retention_multiplier",
            ),
        )


__all__ = ["CONFIG_PREFIX", "TaskSchedulerSettings"]
