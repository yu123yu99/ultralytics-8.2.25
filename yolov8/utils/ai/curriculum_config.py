"""Validated configuration for deterministic curriculum learning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


_CONFIG_PREFIX = "ai.curriculum_learning"
_MISSING = object()
_EXPECTED_FACTORS = {
    "object_count",
    "object_size",
    "object_density",
    "occlusion",
    "image_complexity",
    "class_diversity",
}


def _read(config: Any, name: str) -> Any:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, _MISSING)
    if value is _MISSING:
        raise ValueError(f"缺少课程学习配置: {key}")
    return value


def _read_optional(config: Any, name: str) -> Any:
    return config.get(f"{_CONFIG_PREFIX}.{name}", None)


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数") from exc
    if normalized != value or normalized < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return normalized


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _integer(value, name, minimum=1)


def _bounded_float(
    value: Any,
    name: str,
    minimum: float,
    maximum: float,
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


def _required_bool(config: Any, name: str) -> bool:
    value = _read(config, name)
    if not isinstance(value, bool):
        raise ValueError(f"{_CONFIG_PREFIX}.{name} 必须是布尔值")
    return value


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是非空字符串列表")
    normalized = tuple(
        dict.fromkeys(_nonempty_string(item, name).lower() for item in value)
    )
    if not normalized:
        raise ValueError(f"{name} 必须是非空字符串列表")
    return normalized


def _weights(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("scoring.weights 必须是映射")
    keys = set(value)
    if keys != _EXPECTED_FACTORS:
        missing = sorted(_EXPECTED_FACTORS - keys)
        extra = sorted(keys - _EXPECTED_FACTORS)
        raise ValueError(
            f"scoring.weights 因子不完整，缺少={missing}，多余={extra}"
        )
    normalized = {
        key: _bounded_float(weight, f"scoring.weights.{key}", 0.0, 1.0)
        for key, weight in value.items()
    }
    if not math.isclose(sum(normalized.values()), 1.0, abs_tol=1e-9):
        raise ValueError("scoring.weights 权重之和必须为 1")
    return normalized


@dataclass(frozen=True)
class CurriculumSettings:
    """Runtime policy for sample analysis, planning, and epoch selection."""

    image_extensions: tuple[str, ...]
    recursive_images: bool
    default_sample_size: int | None
    random_seed: int
    max_reported_errors: int
    weights: dict[str, float]
    object_count_reference: float
    object_area_reference: float
    object_density_reference: float
    class_diversity_reference: float
    canny_low_threshold: int
    canny_high_threshold: int
    texture_variance_reference: float
    edge_complexity_weight: float
    texture_complexity_weight: float
    supported_strategies: tuple[str, ...]
    default_strategy: str
    default_num_stages: int
    exponential_growth: float
    default_epochs_per_stage: int
    default_warmup_epochs: int

    @classmethod
    def from_config(cls, config: Any) -> "CurriculumSettings":
        extensions = tuple(
            extension if extension.startswith(".") else f".{extension}"
            for extension in _string_tuple(
                _read(config, "data.image_extensions"),
                "data.image_extensions",
            )
        )
        strategies = _string_tuple(
            _read(config, "planning.supported_strategies"),
            "planning.supported_strategies",
        )
        default_strategy = _nonempty_string(
            _read(config, "planning.default_strategy"),
            "planning.default_strategy",
        ).lower()
        if default_strategy not in strategies:
            raise ValueError("planning.default_strategy 不在支持策略列表中")

        canny_low = _integer(
            _read(config, "scoring.edges.low_threshold"),
            "scoring.edges.low_threshold",
        )
        canny_high = _integer(
            _read(config, "scoring.edges.high_threshold"),
            "scoring.edges.high_threshold",
        )
        if canny_low > 255 or canny_high > 255 or canny_low >= canny_high:
            raise ValueError("边缘阈值必须满足 0 <= low < high <= 255")

        edge_weight = _bounded_float(
            _read(config, "scoring.complexity_weights.edge"),
            "scoring.complexity_weights.edge",
            0.0,
            1.0,
        )
        texture_weight = _bounded_float(
            _read(config, "scoring.complexity_weights.texture"),
            "scoring.complexity_weights.texture",
            0.0,
            1.0,
        )
        if not math.isclose(edge_weight + texture_weight, 1.0, abs_tol=1e-9):
            raise ValueError("scoring.complexity_weights 权重之和必须为 1")

        random_seed = _read(config, "data.random_seed")
        if isinstance(random_seed, bool):
            raise ValueError("data.random_seed 必须是整数")
        try:
            random_seed = int(random_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("data.random_seed 必须是整数") from exc

        return cls(
            image_extensions=extensions,
            recursive_images=_required_bool(config, "data.recursive"),
            default_sample_size=_optional_positive_int(
                _read_optional(config, "data.default_sample_size"),
                "data.default_sample_size",
            ),
            random_seed=random_seed,
            max_reported_errors=_integer(
                _read(config, "data.max_reported_errors"),
                "data.max_reported_errors",
                minimum=1,
            ),
            weights=_weights(_read(config, "scoring.weights")),
            object_count_reference=_bounded_float(
                _read(config, "scoring.references.object_count"),
                "scoring.references.object_count",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            ),
            object_area_reference=_bounded_float(
                _read(config, "scoring.references.object_area"),
                "scoring.references.object_area",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            object_density_reference=_bounded_float(
                _read(config, "scoring.references.object_density"),
                "scoring.references.object_density",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            class_diversity_reference=_bounded_float(
                _read(config, "scoring.references.class_diversity"),
                "scoring.references.class_diversity",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            ),
            canny_low_threshold=canny_low,
            canny_high_threshold=canny_high,
            texture_variance_reference=_bounded_float(
                _read(config, "scoring.references.texture_variance"),
                "scoring.references.texture_variance",
                0.0,
                65025.0,
                minimum_inclusive=False,
            ),
            edge_complexity_weight=edge_weight,
            texture_complexity_weight=texture_weight,
            supported_strategies=strategies,
            default_strategy=default_strategy,
            default_num_stages=_integer(
                _read(config, "planning.default_num_stages"),
                "planning.default_num_stages",
                minimum=1,
            ),
            exponential_growth=_bounded_float(
                _read(config, "planning.exponential_growth"),
                "planning.exponential_growth",
                0.0,
                20.0,
                minimum_inclusive=False,
            ),
            default_epochs_per_stage=_integer(
                _read(config, "schedule.epochs_per_stage"),
                "schedule.epochs_per_stage",
                minimum=1,
            ),
            default_warmup_epochs=_integer(
                _read(config, "schedule.warmup_epochs"),
                "schedule.warmup_epochs",
            ),
        )


__all__ = ["CurriculumSettings"]
