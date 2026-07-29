"""Validated configuration for experiment comparison."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any


CONFIG_PREFIX = "experiment_comparison"
_MISSING = object()
_VALID_DIRECTIONS = frozenset({"maximize", "minimize"})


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
            raise TypeError("Experiment comparison config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing experiment comparison config: {key}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _filename(value: Any, name: str) -> str:
    candidate = _string(value, name)
    path = PurePosixPath(candidate.replace("\\", "/"))
    if path.is_absolute() or len(path.parts) != 1 or path.name in {".", ".."}:
        raise ValueError(f"{name} must be a plain filename")
    return candidate


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a non-empty string sequence")
    values = tuple(_string(item, name) for item in value)
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique values")
    return values


def _model_patterns(value: Any, name: str) -> tuple[str, ...]:
    patterns = _string_tuple(value, name)
    for pattern in patterns:
        path = PurePosixPath(pattern.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{name} must stay inside an experiment directory")
    return patterns


def _report_precision(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 10:
        raise ValueError(f"{name} must be an integer from 0 to 10")
    return value


def _directions(value: Any, name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    normalized: dict[str, str] = {}
    for raw_metric, raw_direction in value.items():
        metric = _string(raw_metric, name).casefold()
        direction = _string(raw_direction, name).casefold()
        if direction not in _VALID_DIRECTIONS:
            raise ValueError(f"{name} values must be maximize or minimize")
        if metric in normalized:
            raise ValueError(f"{name} contains a duplicate metric")
        normalized[metric] = direction
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class ExperimentComparisonSettings:
    experiments_dir: str
    primary_metric: str
    repository_filename: str
    legacy_metadata_filename: str
    legacy_results_filename: str
    model_patterns: tuple[str, ...]
    minimize_metric_tokens: tuple[str, ...]
    metric_directions: Mapping[str, str]
    report_precision: int

    @classmethod
    def from_config(cls, config: Any = None) -> "ExperimentComparisonSettings":
        source = _source(config)
        return cls(
            experiments_dir=_string(
                _read(source, "experiments_dir"),
                f"{CONFIG_PREFIX}.experiments_dir",
            ),
            primary_metric=_string(
                _read(source, "primary_metric"),
                f"{CONFIG_PREFIX}.primary_metric",
            ),
            repository_filename=_filename(
                _read(source, "repository_filename"),
                f"{CONFIG_PREFIX}.repository_filename",
            ),
            legacy_metadata_filename=_filename(
                _read(source, "legacy_metadata_filename"),
                f"{CONFIG_PREFIX}.legacy_metadata_filename",
            ),
            legacy_results_filename=_filename(
                _read(source, "legacy_results_filename"),
                f"{CONFIG_PREFIX}.legacy_results_filename",
            ),
            model_patterns=_model_patterns(
                _read(source, "model_patterns"),
                f"{CONFIG_PREFIX}.model_patterns",
            ),
            minimize_metric_tokens=_normalized_tokens(
                _read(source, "minimize_metric_tokens"),
                f"{CONFIG_PREFIX}.minimize_metric_tokens",
            ),
            metric_directions=_directions(
                _read(source, "metric_directions"),
                f"{CONFIG_PREFIX}.metric_directions",
            ),
            report_precision=_report_precision(
                _read(source, "report_precision"),
                f"{CONFIG_PREFIX}.report_precision",
            ),
        )

    def direction_for(self, metric: str) -> str:
        normalized = _string(metric, "metric").casefold()
        override = self.metric_directions.get(normalized)
        if override is not None:
            return override
        tokens = frozenset(filter(None, re.split(r"[^a-z0-9]+", normalized)))
        return (
            "minimize"
            if tokens.intersection(self.minimize_metric_tokens)
            else "maximize"
        )


def _normalized_tokens(value: Any, name: str) -> tuple[str, ...]:
    tokens = tuple(token.casefold() for token in _string_tuple(value, name))
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"{name} must remain unique after normalization")
    return tokens


__all__ = ["CONFIG_PREFIX", "ExperimentComparisonSettings"]
