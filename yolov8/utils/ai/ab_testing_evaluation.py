"""Pure winner evaluation policies shared by online and offline A/B tests."""

from __future__ import annotations

import math
from typing import Mapping

from yolov8.utils.ai.ab_testing_config import ABTestingSettings
from yolov8.utils.ai.ab_testing_types import ABTestConfig, ModelVariant, TestMetrics


_LOWER_IS_BETTER = frozenset({"avg_inference_time", "error_rate"})


def relative_difference(left: float, right: float) -> float:
    if not math.isfinite(left) or not math.isfinite(right):
        return 0.0
    return min(1.0, abs(left - right) / max(abs(left), abs(right), 1e-12))


def find_runtime_winner(
    config: ABTestConfig,
    metrics: Mapping[str, TestMetrics],
) -> ModelVariant | None:
    eligible = {
        model_id: item
        for model_id, item in metrics.items()
        if item.total_requests >= config.min_requests and item.successful_requests > 0
    }
    if len(eligible) != len(config.model_variants):
        return None
    metric_name = config.success_metric
    direction = -1 if metric_name in _LOWER_IS_BETTER else 1
    ranked = sorted(
        config.model_variants,
        key=lambda variant: direction
        * float(getattr(eligible[variant.model_id], metric_name)),
        reverse=True,
    )
    best = ranked[0]
    baseline = config.model_variants[0]
    if best.model_id == baseline.model_id:
        return baseline
    baseline_value = float(getattr(eligible[baseline.model_id], metric_name))
    best_value = float(getattr(eligible[best.model_id], metric_name))
    improvement = (
        baseline_value - best_value
        if metric_name in _LOWER_IS_BETTER
        else best_value - baseline_value
    )
    denominator = abs(baseline_value)
    relative_improvement = (
        improvement / denominator if denominator > 1e-12 else improvement
    )
    return best if relative_improvement >= config.success_threshold else baseline


def choose_offline_winner(
    model_a_path: str,
    model_b_path: str,
    metrics_a: Mapping[str, int | float],
    metrics_b: Mapping[str, int | float],
    criteria: str,
    settings: ABTestingSettings,
) -> tuple[str, float]:
    error_a = float(metrics_a["error_rate"])
    error_b = float(metrics_b["error_rate"])
    if not math.isclose(error_a, error_b, abs_tol=1e-12):
        return (
            (model_a_path, relative_difference(error_a, error_b))
            if error_a < error_b
            else (model_b_path, relative_difference(error_a, error_b))
        )

    time_a = float(metrics_a["avg_inference_time"])
    time_b = float(metrics_b["avg_inference_time"])
    confidence_a = float(metrics_a["avg_confidence"])
    confidence_b = float(metrics_b["avg_confidence"])

    if criteria == "speed":
        if math.isclose(time_a, time_b, abs_tol=1e-12):
            return (
                (model_a_path, relative_difference(confidence_a, confidence_b))
                if confidence_a >= confidence_b
                else (
                    model_b_path,
                    relative_difference(confidence_a, confidence_b),
                )
            )
        return (
            (model_a_path, relative_difference(time_a, time_b))
            if time_a < time_b
            else (model_b_path, relative_difference(time_a, time_b))
        )

    if criteria in {"confidence", "accuracy"}:
        if math.isclose(confidence_a, confidence_b, abs_tol=1e-12):
            return (
                (model_a_path, relative_difference(time_a, time_b))
                if time_a <= time_b
                else (model_b_path, relative_difference(time_a, time_b))
            )
        return (
            (model_a_path, relative_difference(confidence_a, confidence_b))
            if confidence_a > confidence_b
            else (model_b_path, relative_difference(confidence_a, confidence_b))
        )

    fastest = min(time_a, time_b)
    speed_a = fastest / max(time_a, 1e-12)
    speed_b = fastest / max(time_b, 1e-12)
    max_confidence = max(confidence_a, confidence_b, 1e-12)
    confidence_score_a = confidence_a / max_confidence
    confidence_score_b = confidence_b / max_confidence
    score_a = (
        settings.comprehensive_speed_weight * speed_a
        + settings.comprehensive_confidence_weight * confidence_score_a
        + settings.comprehensive_reliability_weight * (1.0 - error_a)
    )
    score_b = (
        settings.comprehensive_speed_weight * speed_b
        + settings.comprehensive_confidence_weight * confidence_score_b
        + settings.comprehensive_reliability_weight * (1.0 - error_b)
    )
    return (
        (model_a_path, relative_difference(score_a, score_b))
        if score_a >= score_b
        else (model_b_path, relative_difference(score_a, score_b))
    )


__all__ = ["choose_offline_winner", "find_runtime_winner", "relative_difference"]
