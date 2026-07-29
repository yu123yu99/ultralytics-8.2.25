"""Numerically stable distribution metrics and baseline calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from yolov8.data.drift_config import DriftSettings


def probability_distribution(values, *, epsilon: float) -> np.ndarray:
    distribution = np.asarray(values, dtype=np.float64).reshape(-1)
    if distribution.size == 0:
        raise ValueError("distribution must not be empty")
    if not np.all(np.isfinite(distribution)):
        raise ValueError("distribution contains non-finite values")
    if np.any(distribution < 0.0):
        raise ValueError("distribution contains negative values")
    total = float(distribution.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("distribution sum must be positive")
    normalized = distribution / total
    normalized = np.maximum(normalized, epsilon)
    return normalized / float(normalized.sum())


def _pair(p, q, *, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    left = probability_distribution(p, epsilon=epsilon)
    right = probability_distribution(q, epsilon=epsilon)
    if left.shape != right.shape:
        raise ValueError("distributions must have the same shape")
    return left, right


def kl_divergence(p, q, *, epsilon: float) -> float:
    left, right = _pair(p, q, epsilon=epsilon)
    return float(np.sum(left * np.log(left / right)))


def jensen_shannon_distance(p, q, *, epsilon: float) -> float:
    left, right = _pair(p, q, epsilon=epsilon)
    midpoint = (left + right) / 2.0
    divergence = (
        np.sum(left * np.log(left / midpoint))
        + np.sum(right * np.log(right / midpoint))
    ) / 2.0
    normalized = max(0.0, float(divergence) / math.log(2.0))
    return float(min(1.0, math.sqrt(normalized)))


def hellinger_distance(p, q, *, epsilon: float) -> float:
    left, right = _pair(p, q, epsilon=epsilon)
    distance = np.linalg.norm(np.sqrt(left) - np.sqrt(right)) / math.sqrt(2.0)
    return float(min(1.0, max(0.0, distance)))


def symmetric_kl_divergence(p, q, *, epsilon: float) -> float:
    left, right = _pair(p, q, epsilon=epsilon)
    return float(
        (np.sum(left * np.log(left / right)) + np.sum(right * np.log(right / left)))
        / 2.0
    )


def population_stability_index(p, q, *, epsilon: float) -> float:
    left, right = _pair(p, q, epsilon=epsilon)
    return float(np.sum((right - left) * np.log(right / left)))


def calculate_metrics(p, q, *, epsilon: float) -> dict[str, float]:
    return {
        "jensen_shannon_distance": jensen_shannon_distance(p, q, epsilon=epsilon),
        "hellinger_distance": hellinger_distance(p, q, epsilon=epsilon),
        "symmetric_kl_divergence": symmetric_kl_divergence(p, q, epsilon=epsilon),
        "population_stability_index": population_stability_index(p, q, epsilon=epsilon),
        "kl_divergence": kl_divergence(p, q, epsilon=epsilon),
    }


@dataclass(frozen=True)
class CalibrationResult:
    warning_threshold: float
    severe_threshold: float
    source: str
    sample_count: int
    trial_count: int
    quantile_score: float | None

    def to_dict(self) -> dict[str, float | int | str | None]:
        return {
            "warning_threshold": self.warning_threshold,
            "severe_threshold": self.severe_threshold,
            "source": self.source,
            "sample_count": self.sample_count,
            "trial_count": self.trial_count,
            "quantile_score": self.quantile_score,
        }


def calibrate_thresholds(
    feature_vectors: tuple[np.ndarray, ...],
    settings: DriftSettings,
) -> CalibrationResult:
    sample_count = len(feature_vectors)
    if not settings.calibration_enabled:
        return CalibrationResult(
            settings.warning_threshold,
            settings.severe_threshold,
            "configured_disabled",
            sample_count,
            0,
            None,
        )
    if sample_count < settings.calibration_min_samples:
        return CalibrationResult(
            settings.warning_threshold,
            settings.severe_threshold,
            "configured_insufficient_samples",
            sample_count,
            0,
            None,
        )

    vectors = np.asarray(feature_vectors, dtype=np.float64)
    rng = np.random.default_rng(settings.random_seed)
    scores: list[float] = []
    split_at = sample_count // 2
    for _ in range(settings.calibration_trials):
        permutation = rng.permutation(sample_count)
        left = vectors[permutation[:split_at]].mean(axis=0)
        right = vectors[permutation[split_at:]].mean(axis=0)
        scores.append(
            calculate_metrics(left, right, epsilon=settings.epsilon)[
                settings.primary_metric
            ]
        )

    quantile_score = float(np.quantile(scores, settings.calibration_quantile))
    warning = min(
        settings.calibration_ceiling,
        max(settings.calibration_floor, quantile_score * settings.calibration_margin),
    )
    severe = min(
        1.0,
        max(
            warning * settings.calibration_severe_multiplier,
            warning + settings.calibration_floor,
        ),
    )
    return CalibrationResult(
        warning,
        severe,
        "baseline_bootstrap",
        sample_count,
        len(scores),
        quantile_score,
    )


__all__ = [
    "CalibrationResult",
    "calculate_metrics",
    "calibrate_thresholds",
    "hellinger_distance",
    "jensen_shannon_distance",
    "kl_divergence",
    "population_stability_index",
    "probability_distribution",
    "symmetric_kl_divergence",
]
