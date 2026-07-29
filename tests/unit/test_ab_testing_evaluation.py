from __future__ import annotations

from collections import deque

import pytest

from yolov8.utils.ai.ab_testing_config import ABTestingSettings
from yolov8.utils.ai.ab_testing_evaluation import (
    choose_offline_winner,
    find_runtime_winner,
    relative_difference,
)
from yolov8.utils.ai.ab_testing_support import confidence_values, percentile, positive_int
from yolov8.utils.ai.ab_testing_types import ABTestConfig, ModelVariant, TestMetrics


def _settings() -> ABTestingSettings:
    return ABTestingSettings(
        monitor_interval_seconds=0.25,
        thread_join_timeout_seconds=5.0,
        metrics_history_size=1000,
        default_min_requests=2,
        default_success_metric="avg_inference_time",
        default_success_threshold=0.1,
        default_evaluation_criteria="speed",
        offline_warmup_rounds=1,
        offline_alternate_order=True,
        report_directory="runs/reports/ab_tests",
        random_seed=None,
        comprehensive_speed_weight=0.3,
        comprehensive_confidence_weight=0.4,
        comprehensive_reliability_weight=0.3,
    )


def _runtime_config(metric: str, threshold: float = 0.1) -> ABTestConfig:
    return ABTestConfig(
        test_id="evaluation",
        model_variants=[ModelVariant("a", "a.pt"), ModelVariant("b", "b.pt")],
        min_requests=2,
        success_metric=metric,
        success_threshold=threshold,
    )


def _runtime_metrics(
    *,
    a_time: float = 1.0,
    b_time: float = 0.5,
    a_conf: float = 0.5,
    b_conf: float = 0.8,
    a_error: float = 0.1,
    b_error: float = 0.0,
) -> dict[str, TestMetrics]:
    return {
        "a": TestMetrics(
            "a",
            total_requests=2,
            successful_requests=2,
            avg_inference_time=a_time,
            avg_confidence=a_conf,
            error_rate=a_error,
        ),
        "b": TestMetrics(
            "b",
            total_requests=2,
            successful_requests=2,
            avg_inference_time=b_time,
            avg_confidence=b_conf,
            error_rate=b_error,
        ),
    }


def _offline_metrics(
    *,
    inference_time: float,
    confidence: float,
    error_rate: float = 0.0,
) -> dict[str, int | float]:
    return {
        "avg_inference_time": inference_time,
        "avg_confidence": confidence,
        "error_rate": error_rate,
    }


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (1.0, 0.5, 0.5),
        (0.0, 0.0, 0.0),
        (float("inf"), 1.0, 0.0),
        (100.0, -100.0, 1.0),
    ],
)
def test_relative_difference_is_finite_and_bounded(left, right, expected):
    assert relative_difference(left, right) == pytest.approx(expected)


def test_runtime_winner_requires_every_variant_to_be_eligible():
    metrics = _runtime_metrics()
    metrics["b"].successful_requests = 0

    assert find_runtime_winner(_runtime_config("avg_inference_time"), metrics) is None


@pytest.mark.parametrize(
    "metric,threshold,expected",
    [
        ("avg_inference_time", 0.1, "b"),
        ("avg_inference_time", 0.6, "a"),
        ("avg_confidence", 0.1, "b"),
        ("error_rate", 0.1, "b"),
    ],
)
def test_runtime_winner_honors_metric_direction_and_threshold(
    metric,
    threshold,
    expected,
):
    winner = find_runtime_winner(
        _runtime_config(metric, threshold),
        _runtime_metrics(),
    )

    assert winner is not None
    assert winner.model_id == expected


def test_runtime_winner_keeps_baseline_when_it_already_ranks_first():
    winner = find_runtime_winner(
        _runtime_config("avg_inference_time"),
        _runtime_metrics(a_time=0.3, b_time=0.5),
    )

    assert winner is not None
    assert winner.model_id == "a"


@pytest.mark.parametrize(
    "criteria,a,b,expected",
    [
        (
            "speed",
            _offline_metrics(inference_time=0.5, confidence=0.5),
            _offline_metrics(inference_time=1.0, confidence=0.9),
            "a.pt",
        ),
        (
            "speed",
            _offline_metrics(inference_time=1.0, confidence=0.5),
            _offline_metrics(inference_time=1.0, confidence=0.9),
            "b.pt",
        ),
        (
            "confidence",
            _offline_metrics(inference_time=1.0, confidence=0.8),
            _offline_metrics(inference_time=0.5, confidence=0.7),
            "a.pt",
        ),
        (
            "accuracy",
            _offline_metrics(inference_time=1.0, confidence=0.8),
            _offline_metrics(inference_time=0.5, confidence=0.8),
            "b.pt",
        ),
        (
            "comprehensive",
            _offline_metrics(inference_time=0.4, confidence=0.9),
            _offline_metrics(inference_time=1.0, confidence=0.6),
            "a.pt",
        ),
    ],
)
def test_offline_winner_covers_all_evaluation_policies(criteria, a, b, expected):
    winner, confidence = choose_offline_winner(
        "a.pt", "b.pt", a, b, criteria, _settings()
    )

    assert winner == expected
    assert 0.0 <= confidence <= 1.0


def test_offline_winner_prioritizes_reliability_over_requested_policy():
    winner, confidence = choose_offline_winner(
        "a.pt",
        "b.pt",
        _offline_metrics(inference_time=2.0, confidence=0.2, error_rate=0.0),
        _offline_metrics(inference_time=0.1, confidence=0.9, error_rate=0.5),
        "speed",
        _settings(),
    )

    assert winner == "a.pt"
    assert confidence == pytest.approx(1.0)


class _TensorValues:
    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [0.2, 0.8]


class _Boxes:
    conf = _TensorValues()


class _Result:
    boxes = _Boxes()


def test_metric_support_handles_tensor_like_values_and_invalid_results():
    assert confidence_values([_Result(), _Result()]) == [0.2, 0.8, 0.2, 0.8]
    assert confidence_values(object()) == []
    assert percentile(deque(), 0.5) == 0.0
    assert percentile(deque([3.0, 1.0, 2.0]), 0.5) == 2.0


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, float("nan"), "bad"])
def test_positive_int_rejects_lossy_values(value):
    with pytest.raises(ValueError, match="正整数"):
        positive_int(value, "value")


def test_positive_int_accepts_integral_strings_and_floats():
    assert positive_int("3", "value") == 3
    assert positive_int(3.0, "value") == 3
