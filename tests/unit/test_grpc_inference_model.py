from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.api import grpc_inference_model


class _FakeInferenceEngine:
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.loaded_path = "unset"
        self.loaded_device = "unset"
        self.predict_calls = []
        self.predict_raw_calls = []
        self.released = False
        self.active_model_path = "selected-fallback.onnx"
        self.active_backend = "onnx"
        self.active_backend_device = "cuda:0"
        self.backend_policy_status = SimpleNamespace(
            candidate=SimpleNamespace(
                backend="onnx",
                device="cuda:0",
                artifact="selected-fallback.onnx",
                admission="production",
                acceptance="passed",
            ),
            degraded=False,
        )

    def load_model(self, model_path=None, *, runtime_device=None):
        self.loaded_path = model_path
        self.loaded_device = runtime_device
        if model_path is not None:
            self.active_model_path = model_path
            self.active_backend = "pytorch"
            self.active_backend_device = None

    def predict(self, image, **kwargs):
        self.predict_calls.append((image, kwargs))
        detection = SimpleNamespace(
            x1=1,
            y1=2,
            x2=3,
            y2=4,
            confidence=0.75,
            class_id=5,
            class_name="part",
        )
        return SimpleNamespace(
            detections=[detection],
            inference_time_ms=12.5,
        )

    def predict_raw(self, images, **kwargs):
        self.predict_raw_calls.append((images, kwargs))
        box = SimpleNamespace(
            xyxy=np.array([[1.0, 2.0, 3.0, 4.0]]),
            conf=np.array([0.75]),
            cls=np.array([5]),
        )
        return [
            SimpleNamespace(
                boxes=[box],
                names={5: "part"},
                speed={"inference": 6.25},
            )
            for _image in images
        ]

    def release(self):
        self.released = True


def test_grpc_default_model_uses_backend_policy_and_selected_runtime(
    monkeypatch,
):
    monkeypatch.setattr(
        grpc_inference_model,
        "InferenceEngine",
        _FakeInferenceEngine,
    )
    config = object()

    model = grpc_inference_model.GrpcInferenceModel(
        config,
        device="cpu",
    )
    result = model.predict("image")

    assert model._engine.config_manager is config
    assert model._engine.loaded_path is None
    assert model._engine.loaded_device is None
    assert model.model_path == "selected-fallback.onnx"
    assert model.backend == "onnx"
    assert model.device == "cuda:0"
    assert model.backend_status["degraded"] is False
    assert model.backend_status["admission"] == "production"
    assert model._engine.predict_calls == [("image", {})]
    assert result == {
        "boxes": [[1.0, 2.0, 3.0, 4.0]],
        "scores": [0.75],
        "class_ids": [5],
        "class_names": ["part"],
        "inference_time": 12.5,
    }

    model.close()
    assert model._engine.released is True


def test_grpc_explicit_model_preserves_model_and_device_override(monkeypatch):
    monkeypatch.setattr(
        grpc_inference_model,
        "InferenceEngine",
        _FakeInferenceEngine,
    )

    model = grpc_inference_model.GrpcInferenceModel(
        object(),
        model_path="  weights/explicit.pt  ",
        device="cpu",
    )
    model.predict_batch(["one", "two"], batch_size=2)

    assert model._engine.loaded_path == "weights/explicit.pt"
    assert model._engine.loaded_device == "cpu"
    assert model.model_path == "weights/explicit.pt"
    assert model.device == "cpu"
    assert model._engine.predict_raw_calls == [
        (
            ["one", "two"],
            {"device": "cpu", "batch": 2},
        ),
    ]


def test_grpc_model_releases_engine_when_loading_fails(monkeypatch):
    class FailingInferenceEngine(_FakeInferenceEngine):
        instance = None

        def __init__(self, config_manager):
            super().__init__(config_manager)
            type(self).instance = self

        def load_model(self, model_path=None, *, runtime_device=None):
            raise RuntimeError("load failed")

    monkeypatch.setattr(
        grpc_inference_model,
        "InferenceEngine",
        FailingInferenceEngine,
    )

    with pytest.raises(RuntimeError, match="load failed"):
        grpc_inference_model.GrpcInferenceModel(object())

    assert FailingInferenceEngine.instance is not None
    assert FailingInferenceEngine.instance.released is True
