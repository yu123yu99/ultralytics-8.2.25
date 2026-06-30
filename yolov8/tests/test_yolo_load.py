from types import SimpleNamespace

from yolov8.core.inference import inference_engine as inference_engine_module
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.config import get_config
from yolov8.utils.yolo_model_cache import clear_cached_yolo_model


class _FakeYOLO:
    def __init__(self, model_path):
        self.model_path = model_path


def test_inference_engine_load_uses_injected_yolo_loader(monkeypatch):
    model_path = "pytest-injected-yolo.pt"
    clear_cached_yolo_model(model_path)
    monkeypatch.setattr(
        inference_engine_module,
        "load_yolo_module_with_retry",
        lambda logger=None: (SimpleNamespace(), _FakeYOLO),
    )

    try:
        engine = InferenceEngine(get_config("config.yaml"))
        engine.load(model_path)

        assert isinstance(engine.model, _FakeYOLO)
        assert engine.model.model_path == model_path
    finally:
        clear_cached_yolo_model(model_path)
