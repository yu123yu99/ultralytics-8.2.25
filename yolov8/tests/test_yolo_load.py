from types import SimpleNamespace

from yolov8.core.inference import inference_engine as inference_engine_module
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.config import get_config


class _FakeYOLO:
    def __init__(self, model_path):
        self.model_path = model_path


def test_inference_engine_load_uses_injected_yolo_loader(monkeypatch):
    monkeypatch.setattr(
        inference_engine_module,
        "load_yolo_module_with_retry",
        lambda logger=None: (SimpleNamespace(), _FakeYOLO),
    )

    engine = InferenceEngine(get_config("config.yaml"))
    engine.load("yolov8n.pt")

    assert isinstance(engine.model, _FakeYOLO)
    assert engine.model.model_path == "yolov8n.pt"
