"""Configuration contract for read-only multi-backend acceptance benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

from yolov8.utils.auto_tuner_backends import (
    BackendBenchmarkSettings,
    normalize_backend,
)


_CONFIG_PREFIX = "optimization.backend_acceptance"


def _config_get(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise ValueError(f"缺少配置项: {key}")
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        raise ValueError(f"缺少配置项: {key}")
    sentinel = object()
    try:
        value = config.get(key, sentinel)
    except TypeError:
        value = config.get(key, default=sentinel)
    if value is sentinel:
        raise ValueError(f"缺少配置项: {key}")
    return value


def _required_bool(config: Any, key: str) -> bool:
    value = _config_get(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _positive_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} 必须是正整数")
    return value


def _required_choice(
    config: Any,
    key: str,
    *,
    choices: frozenset[str],
) -> str:
    value = str(_config_get(config, key)).strip().casefold()
    if value not in choices:
        supported = ", ".join(sorted(choices))
        raise ValueError(f"{key} must be one of: {supported}")
    return value


def _bounded_float(
    config: Any,
    key: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    value = _config_get(config, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} 必须是数值")
    parsed = float(value)
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{key} 必须位于 [{minimum}, {maximum}]")
    return parsed


def _backend_devices(config: Any) -> dict[str, str]:
    key = f"{_CONFIG_PREFIX}.devices"
    value = _config_get(config, key)
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{key} 必须是非空映射")
    devices: dict[str, str] = {}
    for backend, device in value.items():
        normalized_backend = normalize_backend(backend)
        normalized_device = str(device).strip()
        if not normalized_device:
            raise ValueError(f"{key}.{normalized_backend} 不能为空")
        devices[normalized_backend] = normalized_device
    return devices


@dataclass(frozen=True)
class BackendAcceptanceSettings:
    """All tunable acceptance and benchmark parameters."""

    benchmark_runs: int
    warmup_runs: int
    imgsz: int
    conf: float
    iou: float
    reference_backend: str
    devices: Mapping[str, str]
    maximum_images: int
    image_selection_strategy: str
    rectangular_inference: bool
    parity_confidence_margin: float
    strict_class_counts: bool
    minimum_match_ratio: float
    minimum_box_iou: float
    maximum_confidence_delta: float
    measure_gpu_memory: bool
    isolate_model_cache: bool
    clear_cuda_cache_between_backends: bool

    @classmethod
    def from_config(cls, config: Any) -> "BackendAcceptanceSettings":
        benchmark = BackendBenchmarkSettings.from_config(config)
        parity_confidence_margin = _bounded_float(
            config,
            f"{_CONFIG_PREFIX}.parity_confidence_margin",
            minimum=0.0,
            maximum=1.0,
        )
        if benchmark.conf + parity_confidence_margin > 1.0:
            raise ValueError(
                f"{_CONFIG_PREFIX}.parity_confidence_margin plus "
                "benchmark confidence must not exceed 1.0"
            )
        reference_backend = normalize_backend(
            _config_get(config, f"{_CONFIG_PREFIX}.reference_backend")
        )
        devices = _backend_devices(config)
        if reference_backend not in devices:
            raise ValueError(
                f"{_CONFIG_PREFIX}.devices 缺少参考后端 {reference_backend}"
            )
        return cls(
            benchmark_runs=benchmark.benchmark_runs,
            warmup_runs=benchmark.warmup_runs,
            imgsz=benchmark.imgsz,
            conf=benchmark.conf,
            iou=benchmark.iou,
            reference_backend=reference_backend,
            devices=devices,
            maximum_images=_positive_int(
                config,
                f"{_CONFIG_PREFIX}.maximum_images",
            ),
            image_selection_strategy=_required_choice(
                config,
                f"{_CONFIG_PREFIX}.image_selection_strategy",
                choices=frozenset({"evenly_spaced", "head"}),
            ),
            rectangular_inference=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.rectangular_inference",
            ),
            parity_confidence_margin=parity_confidence_margin,
            strict_class_counts=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.strict_class_counts",
            ),
            minimum_match_ratio=_bounded_float(
                config,
                f"{_CONFIG_PREFIX}.minimum_match_ratio",
                minimum=0.0,
                maximum=1.0,
            ),
            minimum_box_iou=_bounded_float(
                config,
                f"{_CONFIG_PREFIX}.minimum_box_iou",
                minimum=0.0,
                maximum=1.0,
            ),
            maximum_confidence_delta=_bounded_float(
                config,
                f"{_CONFIG_PREFIX}.maximum_confidence_delta",
                minimum=0.0,
                maximum=1.0,
            ),
            measure_gpu_memory=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.measure_gpu_memory",
            ),
            isolate_model_cache=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.isolate_model_cache",
            ),
            clear_cuda_cache_between_backends=_required_bool(
                config,
                f"{_CONFIG_PREFIX}.clear_cuda_cache_between_backends",
            ),
        )

    @property
    def parity_confidence_floor(self) -> float:
        return self.conf + self.parity_confidence_margin

    def device_for(self, backend: str) -> str:
        normalized = normalize_backend(backend)
        try:
            return self.devices[normalized]
        except KeyError as exc:
            raise ValueError(
                f"{_CONFIG_PREFIX}.devices 缺少后端 {normalized}"
            ) from exc


__all__ = ["BackendAcceptanceSettings"]
