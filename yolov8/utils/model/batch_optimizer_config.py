"""Validated configuration for adaptive inference batching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "prediction.batch_optimization"


def _config_get(config: Any, key: str, default: Any) -> Any:
    try:
        return config.get(key, default)
    except TypeError:
        return config.get(key, default=default)


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{key} 必须是布尔值")


def _as_int(value: Any, key: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{key} 必须是大于等于 {minimum} 的整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{key} 必须是大于等于 {minimum} 的整数"
        ) from exc
    if isinstance(value, float) and value != normalized:
        raise ValueError(f"{key} 必须是大于等于 {minimum} 的整数")
    if normalized < minimum:
        raise ValueError(f"{key} 必须是大于等于 {minimum} 的整数")
    return normalized


def _as_float(
    value: Any,
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} 必须是有限数值") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{key} 必须是有限数值")
    if minimum is not None:
        too_small = (
            normalized <= minimum
            if minimum_exclusive
            else normalized < minimum
        )
        if too_small:
            comparator = "大于" if minimum_exclusive else "大于等于"
            raise ValueError(f"{key} 必须{comparator} {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{key} 必须小于等于 {maximum}")
    return normalized


@dataclass(frozen=True, slots=True)
class BatchConfig:
    """Validated adaptive-batching parameters."""

    enabled: bool = False
    initial_batch_size: int = 8
    min_batch_size: int = 1
    max_batch_size: int = 32
    memory_threshold: float = 0.9
    auto_adjust: bool = True
    warmup_iterations: int = 3
    benchmark_iterations: int = 5
    history_size: int = 100
    growth_factor: float = 1.2
    shrink_factor: float = 0.8
    oom_shrink_factor: float = 0.5
    stability_window: int = 3
    throughput_tolerance: float = 0.1
    search_max_iterations: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled 必须是布尔值")
        if not isinstance(self.auto_adjust, bool):
            raise ValueError("auto_adjust 必须是布尔值")
        integer_fields = {
            "initial_batch_size": (self.initial_batch_size, 1),
            "min_batch_size": (self.min_batch_size, 1),
            "max_batch_size": (self.max_batch_size, 1),
            "warmup_iterations": (self.warmup_iterations, 0),
            "benchmark_iterations": (self.benchmark_iterations, 1),
            "history_size": (self.history_size, 1),
            "stability_window": (self.stability_window, 2),
            "search_max_iterations": (self.search_max_iterations, 1),
        }
        for name, (value, minimum) in integer_fields.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
        if not (
            self.min_batch_size
            <= self.initial_batch_size
            <= self.max_batch_size
        ):
            raise ValueError(
                "批量大小必须满足 min_batch_size <= "
                "initial_batch_size <= max_batch_size"
            )
        if self.stability_window > self.history_size:
            raise ValueError("stability_window 不能大于 history_size")

        bounded_fields = {
            "memory_threshold": self.memory_threshold,
            "shrink_factor": self.shrink_factor,
            "oom_shrink_factor": self.oom_shrink_factor,
        }
        for name, value in bounded_fields.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0 < float(value) <= 1
            ):
                raise ValueError(f"{name} 必须在 (0, 1] 范围内")
        if (
            isinstance(self.growth_factor, bool)
            or not isinstance(self.growth_factor, (int, float))
            or not math.isfinite(float(self.growth_factor))
            or self.growth_factor <= 1
        ):
            raise ValueError("growth_factor 必须大于 1")
        if (
            isinstance(self.throughput_tolerance, bool)
            or not isinstance(self.throughput_tolerance, (int, float))
            or not math.isfinite(float(self.throughput_tolerance))
            or not 0 <= self.throughput_tolerance <= 1
        ):
            raise ValueError("throughput_tolerance 必须在 [0, 1] 范围内")

    @classmethod
    def enabled_from_config(cls, config: Any) -> bool:
        if config is None or not callable(getattr(config, "get", None)):
            raise TypeError("批量优化配置对象必须提供 get()")
        return _as_bool(
            _config_get(
                config,
                f"{CONFIG_PREFIX}.enabled",
                False,
            ),
            f"{CONFIG_PREFIX}.enabled",
        )

    @classmethod
    def from_config(cls, config: Any) -> "BatchConfig":
        enabled = cls.enabled_from_config(config)

        def value(name: str, default: Any) -> Any:
            return _config_get(
                config,
                f"{CONFIG_PREFIX}.{name}",
                default,
            )

        return cls(
            enabled=enabled,
            initial_batch_size=_as_int(
                value("initial_batch_size", 8),
                f"{CONFIG_PREFIX}.initial_batch_size",
                minimum=1,
            ),
            min_batch_size=_as_int(
                value("min_batch_size", 1),
                f"{CONFIG_PREFIX}.min_batch_size",
                minimum=1,
            ),
            max_batch_size=_as_int(
                value("max_batch_size", 32),
                f"{CONFIG_PREFIX}.max_batch_size",
                minimum=1,
            ),
            memory_threshold=_as_float(
                value("memory_threshold", 0.9),
                f"{CONFIG_PREFIX}.memory_threshold",
                minimum=0,
                maximum=1,
                minimum_exclusive=True,
            ),
            auto_adjust=_as_bool(
                value("auto_adjust", True),
                f"{CONFIG_PREFIX}.auto_adjust",
            ),
            warmup_iterations=_as_int(
                value("warmup_iterations", 3),
                f"{CONFIG_PREFIX}.warmup_iterations",
            ),
            benchmark_iterations=_as_int(
                value("benchmark_iterations", 5),
                f"{CONFIG_PREFIX}.benchmark_iterations",
                minimum=1,
            ),
            history_size=_as_int(
                value("history_size", 100),
                f"{CONFIG_PREFIX}.history_size",
                minimum=1,
            ),
            growth_factor=_as_float(
                value("growth_factor", 1.2),
                f"{CONFIG_PREFIX}.growth_factor",
                minimum=1,
                minimum_exclusive=True,
            ),
            shrink_factor=_as_float(
                value("shrink_factor", 0.8),
                f"{CONFIG_PREFIX}.shrink_factor",
                minimum=0,
                maximum=1,
                minimum_exclusive=True,
            ),
            oom_shrink_factor=_as_float(
                value("oom_shrink_factor", 0.5),
                f"{CONFIG_PREFIX}.oom_shrink_factor",
                minimum=0,
                maximum=1,
                minimum_exclusive=True,
            ),
            stability_window=_as_int(
                value("stability_window", 3),
                f"{CONFIG_PREFIX}.stability_window",
                minimum=2,
            ),
            throughput_tolerance=_as_float(
                value("throughput_tolerance", 0.1),
                f"{CONFIG_PREFIX}.throughput_tolerance",
                minimum=0,
                maximum=1,
            ),
            search_max_iterations=_as_int(
                value("search_max_iterations", 10),
                f"{CONFIG_PREFIX}.search_max_iterations",
                minimum=1,
            ),
        )


__all__ = ["BatchConfig", "CONFIG_PREFIX"]
