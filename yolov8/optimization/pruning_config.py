"""Validated configuration for structural model pruning."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any


_MISSING = object()
_DEVICE_PATTERN = re.compile(r"^(?:cpu|cuda:\d+)$")


def _required(config: Any, key: str) -> Any:
    getter = getattr(config, "get", None)
    if not callable(getter):
        raise ValueError("pruning config must provide get()")
    try:
        value = getter(key, default=_MISSING)
    except TypeError:
        value = getter(key, _MISSING)
    if value is _MISSING:
        raise KeyError(f"missing required config: {key}")
    return value


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _unit_float(value: Any, key: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be a finite number")
    lower_valid = number >= 0.0 if allow_zero else number > 0.0
    if not lower_valid or number >= 1.0:
        qualifier = "between 0 (inclusive) and 1" if allow_zero else "between 0 and 1"
        raise ValueError(f"{key} must be {qualifier}")
    return number


@dataclass(frozen=True)
class StructuralPruningConfig:
    """Runtime and acceptance contract for physical channel pruning."""

    default_ratio: float
    minimum_ratio: float
    maximum_ratio: float
    image_size: int
    round_to: int
    global_pruning: bool
    device: str
    random_seed: int
    minimum_parameter_reduction: float
    minimum_macs_reduction: float
    minimum_file_reduction: float
    evaluation_batch: int
    evaluation_workers: int
    evaluation_device: str
    evaluation_output_root: str
    minimum_baseline_map50: float
    minimum_map50_retention: float

    def __post_init__(self) -> None:
        default_ratio = _unit_float(
            self.default_ratio,
            "optimization.pruning.default_ratio",
            allow_zero=False,
        )
        minimum_ratio = _unit_float(
            self.minimum_ratio,
            "optimization.pruning.minimum_ratio",
            allow_zero=False,
        )
        maximum_ratio = _unit_float(
            self.maximum_ratio,
            "optimization.pruning.maximum_ratio",
            allow_zero=False,
        )
        if minimum_ratio > maximum_ratio:
            raise ValueError(
                "optimization.pruning.minimum_ratio must not exceed maximum_ratio"
            )
        if not minimum_ratio <= default_ratio <= maximum_ratio:
            raise ValueError(
                "optimization.pruning.default_ratio must be within the configured range"
            )

        image_size = _positive_int(
            self.image_size,
            "optimization.pruning.image_size",
        )
        round_to = _positive_int(
            self.round_to,
            "optimization.pruning.round_to",
        )
        if image_size % 32:
            raise ValueError("optimization.pruning.image_size must be divisible by 32")
        if isinstance(self.global_pruning, bool) is False:
            raise ValueError("optimization.pruning.global_pruning must be a boolean")

        device = str(self.device or "").strip().lower()
        if not _DEVICE_PATTERN.fullmatch(device):
            raise ValueError(
                "optimization.pruning.device must be 'cpu' or an explicit 'cuda:N'"
            )
        if isinstance(self.random_seed, bool) or not isinstance(
            self.random_seed,
            int,
        ):
            raise ValueError("optimization.pruning.random_seed must be an integer")
        if self.random_seed < 0:
            raise ValueError("optimization.pruning.random_seed must not be negative")
        evaluation_batch = _positive_int(
            self.evaluation_batch,
            "optimization.pruning.evaluation_batch",
        )
        if isinstance(self.evaluation_workers, bool) or not isinstance(
            self.evaluation_workers,
            int,
        ):
            raise ValueError(
                "optimization.pruning.evaluation_workers must be an integer"
            )
        if self.evaluation_workers < 0:
            raise ValueError(
                "optimization.pruning.evaluation_workers must not be negative"
            )
        evaluation_device = str(self.evaluation_device or "").strip().lower()
        if not _DEVICE_PATTERN.fullmatch(evaluation_device):
            raise ValueError(
                "optimization.pruning.evaluation_device must be 'cpu' "
                "or an explicit 'cuda:N'"
            )
        evaluation_output_root = str(self.evaluation_output_root or "").strip()
        if not evaluation_output_root:
            raise ValueError(
                "optimization.pruning.evaluation_output_root must not be empty"
            )

        object.__setattr__(self, "default_ratio", default_ratio)
        object.__setattr__(self, "minimum_ratio", minimum_ratio)
        object.__setattr__(self, "maximum_ratio", maximum_ratio)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "round_to", round_to)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "evaluation_batch", evaluation_batch)
        object.__setattr__(
            self,
            "evaluation_device",
            evaluation_device,
        )
        object.__setattr__(
            self,
            "evaluation_output_root",
            evaluation_output_root,
        )
        object.__setattr__(
            self,
            "minimum_parameter_reduction",
            _unit_float(
                self.minimum_parameter_reduction,
                "optimization.pruning.minimum_parameter_reduction",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "minimum_macs_reduction",
            _unit_float(
                self.minimum_macs_reduction,
                "optimization.pruning.minimum_macs_reduction",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "minimum_file_reduction",
            _unit_float(
                self.minimum_file_reduction,
                "optimization.pruning.minimum_file_reduction",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "minimum_baseline_map50",
            _unit_float(
                self.minimum_baseline_map50,
                "optimization.pruning.minimum_baseline_map50",
                allow_zero=False,
            ),
        )
        object.__setattr__(
            self,
            "minimum_map50_retention",
            _unit_float(
                self.minimum_map50_retention,
                "optimization.pruning.minimum_map50_retention",
                allow_zero=False,
            ),
        )

    def validate_ratio(self, ratio: Any) -> float:
        """Validate a requested channel ratio against the deployment policy."""
        normalized = _unit_float(
            ratio,
            "pruning_ratio",
            allow_zero=False,
        )
        if not self.minimum_ratio <= normalized <= self.maximum_ratio:
            raise ValueError(
                "pruning_ratio must be between "
                f"{self.minimum_ratio:.2f} and {self.maximum_ratio:.2f}"
            )
        return normalized


def load_structural_pruning_config(config: Any) -> StructuralPruningConfig:
    """Load the strict structural-pruning contract from unified configuration."""
    prefix = "optimization.pruning"
    return StructuralPruningConfig(
        default_ratio=_required(config, f"{prefix}.default_ratio"),
        minimum_ratio=_required(config, f"{prefix}.minimum_ratio"),
        maximum_ratio=_required(config, f"{prefix}.maximum_ratio"),
        image_size=_required(config, f"{prefix}.image_size"),
        round_to=_required(config, f"{prefix}.round_to"),
        global_pruning=_required(config, f"{prefix}.global_pruning"),
        device=_required(config, f"{prefix}.device"),
        random_seed=_required(config, f"{prefix}.random_seed"),
        minimum_parameter_reduction=_required(
            config,
            f"{prefix}.minimum_parameter_reduction",
        ),
        minimum_macs_reduction=_required(
            config,
            f"{prefix}.minimum_macs_reduction",
        ),
        minimum_file_reduction=_required(
            config,
            f"{prefix}.minimum_file_reduction",
        ),
        evaluation_batch=_required(
            config,
            f"{prefix}.evaluation_batch",
        ),
        evaluation_workers=_required(
            config,
            f"{prefix}.evaluation_workers",
        ),
        evaluation_device=_required(
            config,
            f"{prefix}.evaluation_device",
        ),
        evaluation_output_root=_required(
            config,
            f"{prefix}.evaluation_output_root",
        ),
        minimum_baseline_map50=_required(
            config,
            f"{prefix}.minimum_baseline_map50",
        ),
        minimum_map50_retention=_required(
            config,
            f"{prefix}.minimum_map50_retention",
        ),
    )


__all__ = [
    "StructuralPruningConfig",
    "load_structural_pruning_config",
]
