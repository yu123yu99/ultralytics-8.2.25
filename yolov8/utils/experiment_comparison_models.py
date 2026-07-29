"""Validated data models for experiment comparison."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, List, Optional


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return copy.deepcopy(dict(value))


def _metrics(value: Any) -> Dict[str, float]:
    raw = _mapping(value, "metrics")
    normalized: Dict[str, float] = {}
    for name, metric_value in raw.items():
        metric_name = _required_string(name, "metric name")
        if metric_name in normalized:
            raise ValueError(f"Duplicate metric name after normalization: {metric_name!r}")
        if (
            isinstance(metric_value, bool)
            or not isinstance(metric_value, Real)
            or not math.isfinite(float(metric_value))
        ):
            raise ValueError(f"Metric {metric_name!r} must be a finite number")
        normalized[metric_name] = float(metric_value)
    return normalized


def _training_time(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("training_time must be a non-negative finite number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError("training_time must be a non-negative finite number")
    return normalized


@dataclass(slots=True)
class ExperimentResult:
    """One validated experiment result."""

    experiment_id: str
    experiment_name: str
    config: Dict[str, Any]
    metrics: Dict[str, float]
    training_time: float
    timestamp: str
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.experiment_id = _required_string(self.experiment_id, "experiment_id")
        self.experiment_name = _required_string(
            self.experiment_name,
            "experiment_name",
        )
        self.config = _mapping(self.config, "config")
        self.metrics = _metrics(self.metrics)
        self.training_time = _training_time(self.training_time)
        if not isinstance(self.timestamp, str):
            raise TypeError("timestamp must be a string")
        self.timestamp = self.timestamp.strip()
        if self.model_path is not None:
            self.model_path = _required_string(self.model_path, "model_path")


@dataclass(slots=True)
class ComparisonResult:
    """Structured output of an experiment comparison."""

    experiments: List[ExperimentResult]
    best_by_metric: Dict[str, ExperimentResult]
    best_overall: Optional[ExperimentResult]
    comparison_table: List[Dict[str, Any]]
    recommendations: List[str]

    def __post_init__(self) -> None:
        if not isinstance(self.experiments, list) or any(
            not isinstance(item, ExperimentResult) for item in self.experiments
        ):
            raise TypeError("experiments must be a list of ExperimentResult")
        if not isinstance(self.best_by_metric, dict) or any(
            not isinstance(name, str) or not isinstance(item, ExperimentResult)
            for name, item in self.best_by_metric.items()
        ):
            raise TypeError("best_by_metric must map strings to ExperimentResult")
        if self.best_overall is not None and not isinstance(
            self.best_overall,
            ExperimentResult,
        ):
            raise TypeError("best_overall must be an ExperimentResult or None")
        if not isinstance(self.comparison_table, list) or any(
            not isinstance(row, dict) for row in self.comparison_table
        ):
            raise TypeError("comparison_table must be a list of dictionaries")
        if not isinstance(self.recommendations, list) or any(
            not isinstance(item, str) for item in self.recommendations
        ):
            raise TypeError("recommendations must be a list of strings")
        self.experiments = list(self.experiments)
        self.best_by_metric = dict(self.best_by_metric)
        self.comparison_table = copy.deepcopy(self.comparison_table)
        self.recommendations = list(self.recommendations)


__all__ = ["ComparisonResult", "ExperimentResult"]
