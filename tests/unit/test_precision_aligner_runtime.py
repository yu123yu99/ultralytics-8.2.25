from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from yolov8.optimization.precision_aligner import (
    AlignmentCancelled,
    PrecisionAligner,
)


SETTINGS = {
    "confidence_threshold": 0.25,
    "match_iou_threshold": 0.5,
    "perfect_iou_threshold": 0.98,
    "perfect_box_mae_px": 1.0,
    "perfect_match_ratio": 0.98,
    "high_fidelity_iou_threshold": 0.9,
    "high_fidelity_match_ratio": 0.9,
}


def _result(*detections):
    boxes = [
        SimpleNamespace(
            xyxy=torch.tensor([coordinates], dtype=torch.float32),
            cls=torch.tensor(float(class_id)),
            conf=torch.tensor(confidence),
        )
        for coordinates, class_id, confidence in detections
    ]
    return [SimpleNamespace(boxes=boxes)]


class _PredictionModel:
    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, image_path: str, **kwargs):
        self.calls.append((image_path, kwargs))
        return self.result


def test_precision_aligner_reports_perfect_complete_match() -> None:
    detections = _result(
        ([0, 0, 10, 10], 0, 0.9),
        ([20, 20, 30, 30], 1, 0.8),
    )
    source = _PredictionModel(detections)
    exported = _PredictionModel(detections)
    clock_values = iter([0.0, 0.010, 0.020, 0.025])
    aligner = PrecisionAligner(source, exported, clock=lambda: next(clock_values))

    metrics = aligner.compare_on_image("image.jpg", **SETTINGS)

    assert metrics["alignment_status"] == "完美对齐 (Pixel Perfect)"
    assert metrics["matched_count"] == 2
    assert metrics["match_ratio"] == pytest.approx(1.0)
    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert metrics["speedup_ratio"] == pytest.approx(2.0)
    assert source.calls[0][1]["conf"] == 0.25


def test_precision_aligner_does_not_hide_missing_detections() -> None:
    source = _PredictionModel(
        _result(
            ([0, 0, 10, 10], 0, 0.9),
            ([20, 20, 30, 30], 0, 0.8),
        )
    )
    exported = _PredictionModel(_result(([0, 0, 10, 10], 0, 0.9)))
    aligner = PrecisionAligner(source, exported)

    metrics = aligner.compare_on_image("image.jpg", **SETTINGS)

    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert metrics["matched_count"] == 1
    assert metrics["unmatched_pt_count"] == 1
    assert metrics["match_ratio"] == pytest.approx(2 / 3)
    assert metrics["alignment_status"] == "存在可见漂移 (Significant Drift)"


def test_precision_aligner_treats_two_empty_outputs_as_consistent() -> None:
    aligner = PrecisionAligner(_PredictionModel(_result()), _PredictionModel(_result()))

    metrics = aligner.compare_on_image("image.jpg", **SETTINGS)

    assert metrics["matched_count"] == 0
    assert metrics["match_ratio"] == pytest.approx(1.0)
    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert metrics["alignment_status"] == "无目标，输出一致 (No Detections)"


def test_precision_aligner_cancels_between_model_calls() -> None:
    source = _PredictionModel(_result())
    exported = _PredictionModel(_result())
    checks = iter([False, True])
    aligner = PrecisionAligner(source, exported)

    with pytest.raises(AlignmentCancelled):
        aligner.compare_on_image(
            "image.jpg",
            **SETTINGS,
            should_cancel=lambda: next(checks),
        )

    assert len(source.calls) == 1
    assert exported.calls == []


def test_precision_aligner_rejects_invalid_result_container() -> None:
    aligner = PrecisionAligner(_PredictionModel([]), _PredictionModel(_result()))

    with pytest.raises(RuntimeError, match="PT 模型未返回"):
        aligner.compare_on_image("image.jpg", **SETTINGS)


def test_precision_aligner_rejects_inverted_quality_thresholds() -> None:
    aligner = PrecisionAligner(_PredictionModel(_result()), _PredictionModel(_result()))
    invalid = dict(SETTINGS)
    invalid["perfect_iou_threshold"] = 0.8

    with pytest.raises(ValueError, match="完美对齐 IoU"):
        aligner.compare_on_image("image.jpg", **invalid)
