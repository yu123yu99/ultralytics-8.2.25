"""Validated settings for advanced model ensembles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


SUPPORTED_FUSION_METHODS = frozenset(
    {"stacking", "blending", "weighted_learning", "dynamic"}
)


def _lookup(config: Any, key: str) -> Any:
    if hasattr(config, "get"):
        try:
            value = config.get(key, None)
        except TypeError:
            value = None
        if value is not None:
            return value

    current = config
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _required(config: Any, key: str) -> Any:
    value = _lookup(config, key)
    if value is None:
        raise ValueError(f"Missing advanced ensemble setting: {key}")
    return value


def _strict_bool(config: Any, key: str) -> bool:
    value = _required(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"Advanced ensemble setting must be boolean: {key}")
    return value


def _positive_int(config: Any, key: str) -> int:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"Advanced ensemble setting must be a positive integer: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Advanced ensemble setting must be a positive integer: {key}"
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"Advanced ensemble setting must be a positive integer: {key}")
    if parsed <= 0:
        raise ValueError(f"Advanced ensemble setting must be greater than zero: {key}")
    return parsed


def _bounded_float(
    config: Any,
    key: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"Advanced ensemble setting must be numeric: {key}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Advanced ensemble setting must be numeric: {key}") from exc
    lower_ok = parsed >= minimum if minimum_inclusive else parsed > minimum
    if not math.isfinite(parsed) or not lower_ok or parsed > maximum:
        bracket = "[" if minimum_inclusive else "("
        raise ValueError(
            f"Advanced ensemble setting must be in {bracket}{minimum}, {maximum}]: {key}"
        )
    return parsed


def _positive_float(config: Any, key: str) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"Advanced ensemble setting must be a positive number: {key}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Advanced ensemble setting must be a positive number: {key}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"Advanced ensemble setting must be greater than zero: {key}")
    return parsed


@dataclass(frozen=True)
class AdvancedEnsembleSettings:
    default_fusion_method: str
    min_models: int
    stacking_min_votes: int
    adaptive_enabled: bool
    adaptive_ema_alpha: float
    performance_history_size: int
    learning_max_images: int
    learning_match_iou_threshold: float
    learning_rate: float
    learning_confidence_threshold: float
    max_detections: int
    shutdown_timeout_seconds: float

    @classmethod
    def from_config(cls, config: Any) -> "AdvancedEnsembleSettings":
        prefix = "advanced_ensemble"
        method = str(_required(config, f"{prefix}.default_fusion_method")).strip()
        if method not in SUPPORTED_FUSION_METHODS:
            raise ValueError(f"Unsupported advanced ensemble method: {method}")

        min_models = _positive_int(config, f"{prefix}.min_models")
        stacking_min_votes = _positive_int(
            config, f"{prefix}.stacking_min_votes"
        )
        if min_models < 2:
            raise ValueError("Advanced ensemble min_models must be at least 2")
        if stacking_min_votes < 2:
            raise ValueError("Advanced ensemble stacking_min_votes must be at least 2")

        return cls(
            default_fusion_method=method,
            min_models=min_models,
            stacking_min_votes=stacking_min_votes,
            adaptive_enabled=_strict_bool(config, f"{prefix}.adaptive_enabled"),
            adaptive_ema_alpha=_bounded_float(
                config,
                f"{prefix}.adaptive_ema_alpha",
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            ),
            performance_history_size=_positive_int(
                config, f"{prefix}.performance_history_size"
            ),
            learning_max_images=_positive_int(
                config, f"{prefix}.learning_max_images"
            ),
            learning_match_iou_threshold=_bounded_float(
                config,
                f"{prefix}.learning_match_iou_threshold",
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            ),
            learning_rate=_bounded_float(
                config,
                f"{prefix}.learning_rate",
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            ),
            learning_confidence_threshold=_bounded_float(
                config,
                f"{prefix}.learning_confidence_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            max_detections=_positive_int(config, f"{prefix}.max_detections"),
            shutdown_timeout_seconds=_positive_float(
                config, f"{prefix}.shutdown_timeout_seconds"
            ),
        )


__all__ = [
    "AdvancedEnsembleSettings",
    "SUPPORTED_FUSION_METHODS",
]
