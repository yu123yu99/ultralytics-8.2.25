import pytest

from yolov8.core.inference import inference_engine as engine_module
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.yolo_model_cache import (
    cache_yolo_model,
    clear_cached_yolo_model,
    get_cached_yolo_model,
    get_cached_yolo_model_paths,
)


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class _Model:
    predictor = None


def test_yolo_model_cache_evicts_least_recently_used_entry():
    clear_cached_yolo_model()
    first = _Model()
    second = _Model()
    third = _Model()
    try:
        cache_yolo_model("first.pt", first, max_entries=2)
        cache_yolo_model("second.pt", second, max_entries=2)
        assert get_cached_yolo_model("first.pt") is first

        cache_yolo_model("third.pt", third, max_entries=2)

        assert get_cached_yolo_model("first.pt") is first
        assert get_cached_yolo_model("second.pt") is None
        assert get_cached_yolo_model("third.pt") is third
        assert len(get_cached_yolo_model_paths()) == 2
    finally:
        clear_cached_yolo_model()


def test_inference_engine_release_clears_owned_cache_and_active_instance(monkeypatch):
    cleared = []
    engine = InferenceEngine(
        _Config(
            {
                "inference.model_cache_enabled": True,
                "inference.model_cache_max_entries": 2,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    engine._model = _Model()
    engine._model_path = "second.pt"
    engine._loaded_model_paths = {"first.pt", "second.pt"}
    monkeypatch.setattr(
        engine_module,
        "clear_cached_yolo_model",
        lambda model_path=None: cleared.append(model_path),
    )

    engine.release()

    assert set(cleared) == {"first.pt", "second.pt"}
    assert engine.model is None
    assert engine not in InferenceEngine._active_instances


def test_inference_engine_load_failure_keeps_previous_model(monkeypatch):
    class _FailingYOLO:
        def __init__(self, _model_path):
            raise RuntimeError("invalid checkpoint")

    engine = InferenceEngine(
        _Config(
            {
                "inference.model_cache_enabled": False,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    previous_model = _Model()
    engine._model = previous_model
    engine._model_path = "previous.pt"
    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), _FailingYOLO),
    )

    with pytest.raises(RuntimeError, match="invalid checkpoint"):
        engine.load_model("broken.pt")

    assert engine.model is previous_model
    assert engine._model_path == "previous.pt"
    engine.release()
