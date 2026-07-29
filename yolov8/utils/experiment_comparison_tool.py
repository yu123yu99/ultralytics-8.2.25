#!/usr/bin/env python3
"""Deterministic, offline comparison of local experiment results."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from yolov8.utils.common.file import atomic_write
from yolov8.utils.experiment_comparison_config import ExperimentComparisonSettings
from yolov8.utils.experiment_comparison_models import ComparisonResult, ExperimentResult
from yolov8.utils.experiment_comparison_reporting import render_comparison_report
from yolov8.utils.experiment_comparison_storage import ExperimentResultLoader


class ExperimentComparisonTool:
    """Load and compare experiments without network dependencies."""

    def __init__(
        self,
        experiments_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.settings = ExperimentComparisonSettings.from_config(config)
        configured_dir = experiments_dir if experiments_dir is not None else self.settings.experiments_dir
        if not isinstance(configured_dir, (str, Path)) or not str(configured_dir).strip():
            raise ValueError("experiments_dir is required")
        self.experiments_dir = Path(configured_dir).expanduser().resolve()
        self._loader = ExperimentResultLoader(self.settings, self.logger)

    def load_experiments(
        self,
        experiment_ids: Optional[Sequence[str]] = None,
    ) -> List[ExperimentResult]:
        """Load canonical and legacy experiment records."""

        return self._loader.load(self.experiments_dir, experiment_ids)

    def compare_experiments(
        self,
        experiments: Sequence[ExperimentResult],
        primary_metric: Optional[str] = None,
    ) -> ComparisonResult:
        """Compare experiments using configured per-metric optimization directions."""

        normalized = self._validate_experiments(experiments)
        metric_name = self._primary_metric(primary_metric)
        if not normalized:
            return ComparisonResult([], {}, None, [], [])

        metric_names = sorted({name for experiment in normalized for name in experiment.metrics})
        best_by_metric = {
            name: self._best_experiment(
                [experiment for experiment in normalized if name in experiment.metrics],
                name,
            )
            for name in metric_names
        }
        primary_candidates = [
            experiment for experiment in normalized if metric_name in experiment.metrics
        ]
        best_overall = (
            self._best_experiment(primary_candidates, metric_name)
            if primary_candidates
            else None
        )
        table = [
            {
                "experiment_id": experiment.experiment_id,
                "experiment_name": experiment.experiment_name,
                "training_time": experiment.training_time,
                **{
                    name: experiment.metrics[name] if name in experiment.metrics else None
                    for name in metric_names
                },
            }
            for experiment in normalized
        ]
        recommendations = self._generate_recommendations(
            normalized,
            best_by_metric,
            best_overall,
            metric_name,
        )
        return ComparisonResult(
            normalized,
            best_by_metric,
            best_overall,
            table,
            recommendations,
        )

    def _best_experiment(
        self,
        experiments: Sequence[ExperimentResult],
        metric: str,
    ) -> ExperimentResult:
        direction = self.settings.direction_for(metric)

        def ranking_key(experiment: ExperimentResult) -> tuple[float, float, str]:
            value = experiment.metrics[metric]
            ranked_value = value if direction == "minimize" else -value
            training_time = (
                experiment.training_time
                if experiment.training_time > 0
                else math.inf
            )
            return ranked_value, training_time, experiment.experiment_id

        return min(experiments, key=ranking_key)

    def _generate_recommendations(
        self,
        experiments: Sequence[ExperimentResult],
        best_by_metric: Dict[str, ExperimentResult],
        best_overall: Optional[ExperimentResult],
        primary_metric: Optional[str] = None,
    ) -> List[str]:
        """Generate recommendations only from available, validated values."""

        if not experiments:
            return []

        recommendations: List[str] = []
        resolved_primary = primary_metric or self.settings.primary_metric
        if best_overall is None:
            recommendations.append(f"未找到主指标 {resolved_primary}，无法选出总体最佳实验")
        else:
            learning_rate = self._first_config_value(
                best_overall.config,
                ("lr0", "learning_rate"),
            )
            if learning_rate is not None:
                recommendations.append(
                    f"最佳学习率: {learning_rate} (来自实验 {best_overall.experiment_name})"
                )
            batch_size = self._first_config_value(
                best_overall.config,
                ("batch", "batch_size"),
            )
            if batch_size is not None:
                recommendations.append(
                    f"最佳批次大小: {batch_size} (来自实验 {best_overall.experiment_name})"
                )

        timed = [experiment for experiment in experiments if experiment.training_time > 0]
        if len(timed) > 1:
            fastest = min(
                timed,
                key=lambda experiment: (
                    experiment.training_time,
                    experiment.experiment_id,
                ),
            )
            if fastest.experiment_id != getattr(best_overall, "experiment_id", None):
                recommendations.append(
                    f"最快训练: {fastest.experiment_name} ({fastest.training_time:.1f}小时)"
                )

        if len({experiment.experiment_id for experiment in best_by_metric.values()}) > 1:
            recommendations.append("不同指标的最佳实验不同，建议根据应用场景选择")
        return recommendations

    def generate_comparison_report(
        self,
        comparison: ComparisonResult,
        output_path: Optional[str] = None,
    ) -> str:
        """Render a deterministic report and optionally write it atomically."""

        report_text = render_comparison_report(
            comparison,
            precision=self.settings.report_precision,
        )
        if output_path is not None:
            if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
                raise ValueError("output_path must be a non-empty path")
            destination = Path(output_path).expanduser()
            if destination.exists() and destination.is_dir():
                raise IsADirectoryError(f"Report output path is a directory: {destination}")
            if not atomic_write(destination, report_text, encoding="utf-8"):
                raise OSError(f"Unable to atomically write comparison report: {destination}")
            self.logger.info("Comparison report saved: %s", destination)
        return report_text

    @staticmethod
    def _validate_experiments(
        experiments: Sequence[ExperimentResult],
    ) -> List[ExperimentResult]:
        if isinstance(experiments, (str, bytes)) or not isinstance(experiments, Sequence):
            raise TypeError("experiments must be a sequence of ExperimentResult")
        normalized = list(experiments)
        if any(not isinstance(experiment, ExperimentResult) for experiment in normalized):
            raise TypeError("experiments must contain only ExperimentResult values")
        identifiers = [experiment.experiment_id for experiment in normalized]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("experiment identifiers must be unique")
        return normalized

    def _primary_metric(self, value: Optional[str]) -> str:
        candidate = self.settings.primary_metric if value is None else value
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("primary_metric must be a non-empty string")
        return candidate.strip()

    @staticmethod
    def _first_config_value(config: Dict[str, Any], names: Sequence[str]) -> Any:
        for name in names:
            if name in config and config[name] is not None:
                return config[name]
        return None


def create_experiment_comparison_tool(
    experiments_dir: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    *,
    config: Any = None,
) -> ExperimentComparisonTool:
    """Create an experiment comparison tool."""

    return ExperimentComparisonTool(experiments_dir, logger, config=config)


__all__ = [
    "ComparisonResult",
    "ExperimentComparisonTool",
    "ExperimentResult",
    "create_experiment_comparison_tool",
]
