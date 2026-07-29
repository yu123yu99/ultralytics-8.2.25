from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

import yolov8.core.inference_engine as compatibility_module


class Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeUnifiedEngine:
    def __init__(self, config) -> None:
        self.config = config if config is not None else Config()
        self.model = object()
        self.loaded_paths = []
        self.prediction_calls = []
        self.result = SimpleNamespace(detections=[])
        self.release_calls = 0

    def load(self, path=None) -> None:
        self.loaded_paths.append(path)

    def predict(self, source=None, **kwargs):
        self.prediction_calls.append((source, kwargs))
        return self.result

    def release(self) -> None:
        self.release_calls += 1


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        compatibility_module,
        "UnifiedInferenceEngine",
        FakeUnifiedEngine,
    )
    return compatibility_module.InferenceEngine(Config())


def test_constructor_uses_unified_engine_config_and_model(monkeypatch):
    monkeypatch.setattr(
        compatibility_module,
        "UnifiedInferenceEngine",
        FakeUnifiedEngine,
    )
    configured = Config()
    configured_engine = compatibility_module.InferenceEngine(configured)
    default_engine = compatibility_module.InferenceEngine()

    assert configured_engine.cfg is configured
    assert configured_engine.model is configured_engine._engine.model
    assert isinstance(default_engine.cfg, Config)


def test_load_and_release_delegate_to_unified_engine(engine):
    engine.load("weights.pt")
    engine.load()
    engine.release()

    assert engine._engine.loaded_paths == ["weights.pt", None]
    assert engine._engine.release_calls == 1


def test_predict_prefers_image_and_converts_detection_schema(engine):
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    engine._engine.result = SimpleNamespace(
        detections=[
            SimpleNamespace(
                class_id=2,
                class_name="part",
                confidence=0.87654,
                x1=1.234,
                y1=2.345,
                x2=8.765,
                y2=9.876,
            )
        ]
    )

    result = engine.predict(
        image,
        source="ignored.jpg",
        conf=0.4,
    )

    assert engine._engine.prediction_calls == [
        (image, {"conf": 0.4})
    ]
    assert result == [
        {
            "class_id": 2,
            "class_name": "part",
            "confidence": 0.8765,
            "bbox": [1.23, 2.35, 8.77, 9.88],
        }
    ]


def test_predict_accepts_source_keyword_and_empty_result(engine):
    assert engine.predict(source="image.jpg", iou=0.6) == []
    assert engine._engine.prediction_calls == [
        ("image.jpg", {"iou": 0.6}),
    ]


def test_run_preserves_camera_zero_and_resolved_options(engine, monkeypatch):
    calls = []
    predict_module = types.ModuleType("yolov8.core.predict")
    predict_module.main = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "yolov8.core.predict", predict_module)
    monkeypatch.setattr(
        compatibility_module,
        "get_inference_model_path",
        lambda _cfg: "weights.pt",
    )
    monkeypatch.setattr(
        compatibility_module,
        "build_inference_params",
        lambda _cfg: {
            "conf": 0.0,
            "iou": 0.0,
            "device": "cpu",
            "imgsz": 320,
            "half": False,
        },
    )

    engine.run(source=0)

    assert calls == [
        {
            "source": 0,
            "model": "weights.pt",
            "conf": 0.0,
            "iou": 0.0,
        }
    ]


def test_run_omits_unset_optional_arguments(engine, monkeypatch):
    calls = []
    predict_module = types.ModuleType("yolov8.core.predict")
    predict_module.main = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "yolov8.core.predict", predict_module)
    monkeypatch.setattr(
        compatibility_module,
        "get_inference_model_path",
        lambda _cfg: "",
    )
    monkeypatch.setattr(
        compatibility_module,
        "build_inference_params",
        lambda _cfg: {
            "conf": None,
            "iou": None,
            "device": None,
            "imgsz": None,
            "half": None,
        },
    )

    engine.run()

    assert calls == [{}]


def test_run_demo_reads_configured_source(engine, monkeypatch, caplog):
    engine.cfg.values["inference.source"] = "demo.mp4"
    calls = []
    monkeypatch.setattr(engine, "run", lambda source=None: calls.append(source))

    engine.run_demo()

    assert calls == ["demo.mp4"]
    assert "delegates to the real prediction pipeline" in caplog.text


def test_context_manager_releases_and_preserves_body_exception(engine):
    with pytest.raises(ValueError, match="body"):
        with engine as entered:
            assert entered is engine
            raise ValueError("body")

    assert engine._engine.release_calls == 1
