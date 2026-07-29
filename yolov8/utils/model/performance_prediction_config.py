"""Validated policy for model performance prediction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_PREFIX = "training.performance_prediction"
_MISSING = object()


def _read(config: Any, name: str) -> Any:
    key = f"{_PREFIX}.{name}"
    value = config.get(key, _MISSING)
    if value is _MISSING:
        raise ValueError(f"缺少性能预测配置: {key}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数") from exc
    if normalized != value or normalized < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return normalized


def _number(
    value: Any,
    name: str,
    minimum: float = 0.0,
    maximum: float = float("inf"),
    *,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    minimum_ok = (
        normalized >= minimum if minimum_inclusive else normalized > minimum
    )
    if not math.isfinite(normalized) or not minimum_ok or normalized > maximum:
        left = "[" if minimum_inclusive else "("
        raise ValueError(f"{name} 必须位于 {left}{minimum}, {maximum}]")
    return normalized


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是非空字符串列表")
    normalized = tuple(dict.fromkeys(_string(item, name).lower() for item in value))
    if not normalized:
        raise ValueError(f"{name} 必须是非空字符串列表")
    return normalized


@dataclass(frozen=True)
class ModelProfile:
    weights_size_mb: float
    training_seconds_per_batch: dict[str, float]
    inference_batch_latency_ms: dict[str, float]
    gpu_memory_gb_at_reference_batch: float


@dataclass(frozen=True)
class GpuTier:
    capacity_gb: float
    label: str


@dataclass(frozen=True)
class PerformancePredictionSettings:
    history_file: Path
    reference_input_size: int
    reference_batch_size: int
    default_model_profile: str
    default_device: str
    supported_devices: tuple[str, ...]
    history_max_records: int
    history_nearest_neighbors: int
    medium_confidence_samples: int
    high_confidence_samples: int
    maximum_history_weight: float
    history_distance_floor: float
    history_distance_weights: dict[str, float]
    batch_efficiency_exponent: float
    memory_fixed_fraction: float
    checkpoint_interval_epochs: int
    extra_checkpoint_count: int
    log_space_gb: float
    cpu_memory_multiplier: float
    hourly_cost_usd: dict[str, float]
    cost_currency: str
    model_profiles: dict[str, ModelProfile]
    gpu_tiers: tuple[GpuTier, ...]
    gpu_overflow_label: str
    gpu_not_required_label: str
    small_batch_threshold: int
    large_batch_threshold: int
    cpu_dataset_threshold: int
    small_dataset_threshold: int
    large_model_profiles: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Any) -> "PerformancePredictionSettings":
        devices = _strings(_read(config, "supported_devices"), "supported_devices")
        profiles = cls._profiles(_read(config, "models"), devices)
        default_profile = _string(
            _read(config, "default_model_profile"),
            "default_model_profile",
        ).lower()
        if default_profile not in profiles:
            raise ValueError("default_model_profile 不在模型配置中")
        default_device = _string(
            _read(config, "default_device"),
            "default_device",
        ).lower()
        if default_device != "auto" and default_device not in devices:
            raise ValueError("default_device 必须是 auto 或支持设备")

        medium_samples = _integer(
            _read(config, "history.medium_confidence_samples"),
            "history.medium_confidence_samples",
            1,
        )
        high_samples = _integer(
            _read(config, "history.high_confidence_samples"),
            "history.high_confidence_samples",
            1,
        )
        if high_samples < medium_samples:
            raise ValueError("高置信度历史样本数不能小于中置信度阈值")

        small_batch = _integer(
            _read(config, "recommendations.small_batch_threshold"),
            "recommendations.small_batch_threshold",
            1,
        )
        large_batch = _integer(
            _read(config, "recommendations.large_batch_threshold"),
            "recommendations.large_batch_threshold",
            1,
        )
        if large_batch <= small_batch:
            raise ValueError("大批次阈值必须大于小批次阈值")

        tiers = cls._gpu_tiers(_read(config, "gpu.tiers"))
        hourly_costs = cls._device_numbers(
            _read(config, "pricing.hourly_usd"),
            "pricing.hourly_usd",
            devices,
            allow_zero=True,
        )
        large_profiles = _strings(
            _read(config, "recommendations.large_model_profiles"),
            "recommendations.large_model_profiles",
        )
        unknown_large = set(large_profiles) - set(profiles)
        if unknown_large:
            raise ValueError(
                f"large_model_profiles 包含未知模型: {sorted(unknown_large)}"
            )

        return cls(
            history_file=Path(
                _string(_read(config, "history_file"), "history_file")
            ),
            reference_input_size=_integer(
                _read(config, "reference_input_size"),
                "reference_input_size",
                1,
            ),
            reference_batch_size=_integer(
                _read(config, "resource.reference_batch_size"),
                "resource.reference_batch_size",
                1,
            ),
            default_model_profile=default_profile,
            default_device=default_device,
            supported_devices=devices,
            history_max_records=_integer(
                _read(config, "history.max_records"),
                "history.max_records",
                1,
            ),
            history_nearest_neighbors=_integer(
                _read(config, "history.nearest_neighbors"),
                "history.nearest_neighbors",
                1,
            ),
            medium_confidence_samples=medium_samples,
            high_confidence_samples=high_samples,
            maximum_history_weight=_number(
                _read(config, "history.maximum_weight"),
                "history.maximum_weight",
                0.0,
                1.0,
            ),
            history_distance_floor=_number(
                _read(config, "history.distance_floor"),
                "history.distance_floor",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            history_distance_weights=cls._distance_weights(
                _read(config, "history.distance_weights")
            ),
            batch_efficiency_exponent=_number(
                _read(config, "scaling.batch_efficiency_exponent"),
                "scaling.batch_efficiency_exponent",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            memory_fixed_fraction=_number(
                _read(config, "scaling.memory_fixed_fraction"),
                "scaling.memory_fixed_fraction",
                0.0,
                1.0,
            ),
            checkpoint_interval_epochs=_integer(
                _read(config, "resource.checkpoint_interval_epochs"),
                "resource.checkpoint_interval_epochs",
                1,
            ),
            extra_checkpoint_count=_integer(
                _read(config, "resource.extra_checkpoint_count"),
                "resource.extra_checkpoint_count",
            ),
            log_space_gb=_number(
                _read(config, "resource.log_space_gb"),
                "resource.log_space_gb",
            ),
            cpu_memory_multiplier=_number(
                _read(config, "resource.cpu_memory_multiplier"),
                "resource.cpu_memory_multiplier",
                0.0,
                minimum_inclusive=False,
            ),
            hourly_cost_usd=hourly_costs,
            cost_currency=_string(
                _read(config, "pricing.currency"),
                "pricing.currency",
            ).upper(),
            model_profiles=profiles,
            gpu_tiers=tiers,
            gpu_overflow_label=_string(
                _read(config, "gpu.overflow_label"),
                "gpu.overflow_label",
            ),
            gpu_not_required_label=_string(
                _read(config, "gpu.not_required_label"),
                "gpu.not_required_label",
            ),
            small_batch_threshold=small_batch,
            large_batch_threshold=large_batch,
            cpu_dataset_threshold=_integer(
                _read(config, "recommendations.cpu_dataset_threshold"),
                "recommendations.cpu_dataset_threshold",
                1,
            ),
            small_dataset_threshold=_integer(
                _read(config, "recommendations.small_dataset_threshold"),
                "recommendations.small_dataset_threshold",
                1,
            ),
            large_model_profiles=large_profiles,
        )

    @staticmethod
    def _distance_weights(value: Any) -> dict[str, float]:
        expected = {
            "dataset_size",
            "batch_size",
            "input_size",
            "model_mismatch",
            "device_mismatch",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError(
                f"history.distance_weights 必须覆盖 {sorted(expected)}"
            )
        weights = {
            key: _number(
                weight,
                f"history.distance_weights.{key}",
                0.0,
            )
            for key, weight in value.items()
        }
        if not any(weight > 0.0 for weight in weights.values()):
            raise ValueError("history.distance_weights 不能全部为 0")
        return weights

    @staticmethod
    def _device_numbers(
        value: Any,
        name: str,
        devices: tuple[str, ...],
        *,
        allow_zero: bool,
    ) -> dict[str, float]:
        if not isinstance(value, dict):
            raise ValueError(f"{name} 必须是设备到数值的映射")
        if set(value) != set(devices):
            raise ValueError(f"{name} 必须覆盖设备 {list(devices)}")
        return {
            device: _number(
                value[device],
                f"{name}.{device}",
                0.0,
                minimum_inclusive=allow_zero,
            )
            for device in devices
        }

    @classmethod
    def _profiles(
        cls,
        value: Any,
        devices: tuple[str, ...],
    ) -> dict[str, ModelProfile]:
        if not isinstance(value, dict) or not value:
            raise ValueError("models 必须是非空模型配置映射")
        profiles = {}
        for raw_name, raw_profile in value.items():
            name = _string(raw_name, "models.name").lower()
            if not isinstance(raw_profile, dict):
                raise ValueError(f"models.{name} 必须是映射")
            profiles[name] = ModelProfile(
                weights_size_mb=_number(
                    raw_profile.get("weights_size_mb"),
                    f"models.{name}.weights_size_mb",
                    0.0,
                    minimum_inclusive=False,
                ),
                training_seconds_per_batch=cls._device_numbers(
                    raw_profile.get("training_seconds_per_batch"),
                    f"models.{name}.training_seconds_per_batch",
                    devices,
                    allow_zero=False,
                ),
                inference_batch_latency_ms=cls._device_numbers(
                    raw_profile.get("inference_batch_latency_ms"),
                    f"models.{name}.inference_batch_latency_ms",
                    devices,
                    allow_zero=False,
                ),
                gpu_memory_gb_at_reference_batch=_number(
                    raw_profile.get("gpu_memory_gb_at_reference_batch"),
                    f"models.{name}.gpu_memory_gb_at_reference_batch",
                    0.0,
                    minimum_inclusive=False,
                ),
            )
        return profiles

    @staticmethod
    def _gpu_tiers(value: Any) -> tuple[GpuTier, ...]:
        if not isinstance(value, list) or not value:
            raise ValueError("gpu.tiers 必须是非空列表")
        tiers = []
        for index, item in enumerate(value):
            if not isinstance(item, dict):
                raise ValueError(f"gpu.tiers[{index}] 必须是映射")
            tiers.append(
                GpuTier(
                    capacity_gb=_number(
                        item.get("capacity_gb"),
                        f"gpu.tiers[{index}].capacity_gb",
                        0.0,
                        minimum_inclusive=False,
                    ),
                    label=_string(
                        item.get("label"),
                        f"gpu.tiers[{index}].label",
                    ),
                )
            )
        capacities = [tier.capacity_gb for tier in tiers]
        if capacities != sorted(set(capacities)):
            raise ValueError("gpu.tiers 容量必须严格递增")
        return tuple(tiers)


__all__ = [
    "GpuTier",
    "ModelProfile",
    "PerformancePredictionSettings",
]
