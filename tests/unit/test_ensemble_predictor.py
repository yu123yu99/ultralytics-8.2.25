from __future__ import annotations

import numpy as np
import pytest

from yolov8.core.ensemble_predictor import (
    EnsembleHybridPredictor,
    simple_box_fusion,
)


class _Runtime:
    def __init__(self, result=None):
        self.models = [object(), object()]
        self.result = result or {
            "boxes": np.array([[1, 2, 30, 40]], dtype=np.float32),
            "scores": np.array([0.8], dtype=np.float32),
            "classes": np.array([3], dtype=np.int64),
            "source_models": ("model_0", "model_1"),
            "fusion_method": "blending",
        }
        self.calls = []
        self.closed = False

    def predict(self, source, **kwargs):
        self.calls.append((source, dict(kwargs)))
        return self.result

    def get_statistics(self):
        return {"total_predictions": len(self.calls)}

    def shutdown(self):
        self.closed = True


def _predictor(runtime, *, device="auto"):
    captured = {}

    def factory(model_paths, **kwargs):
        captured["paths"] = tuple(model_paths)
        captured["kwargs"] = kwargs
        return runtime

    predictor = EnsembleHybridPredictor(
        ["a.pt", "b.pt"],
        device=device,
        fusion_method="blending",
        config_manager=object(),
        model_loader=lambda _path: object(),
        runtime_factory=factory,
    )
    return predictor, captured


def test_legacy_box_fusion_is_class_aware_and_preserves_metadata():
    first = [0, 0, 10, 10, 0.9, 0, "first"]
    overlap = [1, 1, 11, 11, 0.8, 0, "second"]
    other_class = [1, 1, 11, 11, 0.7, 1, "third"]
    fused = simple_box_fusion([first], [overlap, other_class], 0.5)
    assert fused == [first, other_class]
    assert simple_box_fusion([], []) == []
    with pytest.raises(ValueError, match="xyxy"):
        simple_box_fusion([[1, 2, 3]], [])


def test_predictor_maps_validated_runtime_results_to_legacy_contract():
    runtime = _Runtime()
    predictor, captured = _predictor(runtime, device="cuda:0")
    frame = np.zeros((64, 96, 3), dtype=np.uint8)

    results = predictor.predict_hybrid(
        frame,
        conf=0.2,
        iou_threshold=0.4,
        fusion_method="dynamic",
    )

    assert captured["paths"] == ("a.pt", "b.pt")
    assert captured["kwargs"]["fusion_method"] == "blending"
    assert results == [
        {
            "bbox": [1.0, 2.0, 30.0, 40.0],
            "conf": pytest.approx(0.8),
            "cls": 3,
            "model_origin": -1,
            "source_models": ("model_0", "model_1"),
            "fusion_method": "blending",
        }
    ]
    assert runtime.calls[0][0] is frame
    assert runtime.calls[0][1] == {
        "conf": 0.2,
        "iou": 0.4,
        "device": "cuda:0",
        "fusion_method": "dynamic",
        "stream": False,
    }
    assert predictor.get_statistics() == {"total_predictions": 1}
    assert predictor.models == runtime.models
    assert predictor.models is not runtime.models


@pytest.mark.parametrize(
    "frame",
    [
        np.array([], dtype=np.uint8),
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_predictor_rejects_invalid_frames_before_runtime(frame):
    runtime = _Runtime()
    predictor, _ = _predictor(runtime)
    with pytest.raises(ValueError, match="frame_bgr"):
        predictor.predict_hybrid(frame)
    assert runtime.calls == []


def test_predictor_rejects_unexpected_batched_result():
    runtime = _Runtime(result=[])
    runtime.result = []
    predictor, _ = _predictor(runtime)
    with pytest.raises(RuntimeError, match="batched"):
        predictor.predict_hybrid(np.zeros((10, 10, 3), dtype=np.uint8))


def test_predictor_normalizes_auto_device_and_closes_as_context_manager():
    runtime = _Runtime()
    predictor, _ = _predictor(runtime, device="auto")
    with predictor as active:
        active.predict_hybrid(np.zeros((10, 10, 3), dtype=np.uint8))
    assert runtime.calls[0][1]["device"] is None
    assert runtime.closed is True
