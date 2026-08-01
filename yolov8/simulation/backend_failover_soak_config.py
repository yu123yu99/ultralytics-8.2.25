"""Validated configuration for repeated real-backend failover soak tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from yolov8.simulation.real_backend_failover_config import (
    _MISSING,
    _config_get,
    _finite_float,
)


_SOAK_CONFIG_PREFIX = "inference.backend_policy.real_drill.soak"


def _positive_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if value is _MISSING or isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if not parsed.is_integer() or parsed <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return int(parsed)


def _non_negative_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if value is _MISSING or isinstance(value, bool):
        raise ValueError(f"{key} must be a non-negative integer")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a non-negative integer") from exc
    if not parsed.is_integer() or parsed < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return int(parsed)


def _required_bool(config: Any, key: str) -> bool:
    value = _config_get(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _ratio(config: Any, key: str) -> float:
    value = _finite_float(config, key, allow_zero=True)
    if value > 1.0:
        raise ValueError(f"{key} must be between 0 and 1")
    return value


def _provider_names(config: Any, key: str) -> tuple[str, ...]:
    value = _config_get(config, key)
    if (
        value is _MISSING
        or isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
    ):
        raise ValueError(f"{key} must be a non-empty list")
    providers = tuple(dict.fromkeys(str(item or "").strip().lower() for item in value))
    if not providers or any(not provider for provider in providers):
        raise ValueError(f"{key} must contain non-empty provider names")
    return providers


@dataclass(frozen=True, slots=True)
class BackendFailoverSoakSettings:
    """Bounds and acceptance thresholds for one repeated failover soak."""

    rounds: int
    warmup_requests: int
    requests_per_phase: int
    worker_count: int
    request_interval_sec: float
    phase_timeout_sec: float
    worker_join_timeout_sec: float
    maximum_request_failure_ratio: float
    maximum_p95_latency_ms: float
    maximum_transition_latency_ms: float
    minimum_detection_match_ratio: float
    maximum_rss_growth_mb: float
    maximum_gpu_memory_growth_mb: float
    gpu_device_index: int
    require_gpu_telemetry: bool
    gpu_telemetry_providers: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Any) -> "BackendFailoverSoakSettings":
        prefix = _SOAK_CONFIG_PREFIX
        settings = cls(
            rounds=_positive_int(config, f"{prefix}.rounds"),
            warmup_requests=_positive_int(config, f"{prefix}.warmup_requests"),
            requests_per_phase=_positive_int(
                config,
                f"{prefix}.requests_per_phase",
            ),
            worker_count=_positive_int(config, f"{prefix}.worker_count"),
            request_interval_sec=_finite_float(
                config,
                f"{prefix}.request_interval_sec",
                allow_zero=True,
            ),
            phase_timeout_sec=_finite_float(
                config,
                f"{prefix}.phase_timeout_sec",
                allow_zero=False,
            ),
            worker_join_timeout_sec=_finite_float(
                config,
                f"{prefix}.worker_join_timeout_sec",
                allow_zero=False,
            ),
            maximum_request_failure_ratio=_ratio(
                config,
                f"{prefix}.maximum_request_failure_ratio",
            ),
            maximum_p95_latency_ms=_finite_float(
                config,
                f"{prefix}.maximum_p95_latency_ms",
                allow_zero=False,
            ),
            maximum_transition_latency_ms=_finite_float(
                config,
                f"{prefix}.maximum_transition_latency_ms",
                allow_zero=False,
            ),
            minimum_detection_match_ratio=_ratio(
                config,
                f"{prefix}.minimum_detection_match_ratio",
            ),
            maximum_rss_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_rss_growth_mb",
                allow_zero=True,
            ),
            maximum_gpu_memory_growth_mb=_finite_float(
                config,
                f"{prefix}.maximum_gpu_memory_growth_mb",
                allow_zero=True,
            ),
            gpu_device_index=_non_negative_int(
                config,
                f"{prefix}.gpu_device_index",
            ),
            require_gpu_telemetry=_required_bool(
                config,
                f"{prefix}.require_gpu_telemetry",
            ),
            gpu_telemetry_providers=_provider_names(
                config,
                f"{prefix}.gpu_telemetry_providers",
            ),
        )
        if settings.request_interval_sec >= settings.phase_timeout_sec:
            raise ValueError(
                f"{prefix}.request_interval_sec must be less than phase_timeout_sec"
            )
        return settings

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = ["BackendFailoverSoakSettings"]
