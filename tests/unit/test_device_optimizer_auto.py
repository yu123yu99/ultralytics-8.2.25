import logging

import pytest

from yolov8.optimization import exporter as exporter_module
from yolov8.optimization.device_optimizer import DeviceOptimizer


class _Detector:
    def __init__(self, detected):
        self.detected = detected
        self.calls = 0

    def detect(self):
        self.calls += 1
        return self.detected


class _Exporter:
    calls = []

    def __init__(self, model_path, _logger, _config, **kwargs):
        self.model_path = model_path
        self.model_instance = kwargs.get("model_instance")

    def export_tensorrt(self, **kwargs):
        self.calls.append(("tensorrt", kwargs))
        return "model.engine"

    def export_onnx(self, **kwargs):
        self.calls.append(("onnx", kwargs))
        return "model.onnx"


def test_auto_target_uses_detected_device_strategy(monkeypatch):
    detector = _Detector("gpu")
    optimizer = object.__new__(DeviceOptimizer)
    optimizer.model_path = "model.pt"
    optimizer.logger = logging.getLogger("test.device_optimizer_auto")
    optimizer.config = None
    optimizer.model = None
    optimizer.device_detector = detector
    _Exporter.calls = []
    monkeypatch.setattr(exporter_module, "ModelExporter", _Exporter)

    result = optimizer.optimize_for_device("auto", auto_detect=True)

    assert result == "model.engine"
    assert detector.calls == 1
    assert _Exporter.calls == [("tensorrt", {"fp16": True})]


def test_device_optimizer_reuses_model_and_propagates_export_failure(monkeypatch):
    loaded_model = object()
    optimizer = object.__new__(DeviceOptimizer)
    optimizer.model_path = "model.pt"
    optimizer.logger = logging.getLogger("test.device_optimizer_failure")
    optimizer.config = None
    optimizer.model = loaded_model
    optimizer.device_detector = _Detector("cpu")

    class FailingExporter(_Exporter):
        def __init__(self, model_path, _logger, _config, **kwargs):
            super().__init__(model_path, _logger, _config, **kwargs)
            assert self.model_instance is loaded_model

        def export_onnx(self, **_kwargs):
            raise RuntimeError("backend failed")

    monkeypatch.setattr(exporter_module, "ModelExporter", FailingExporter)

    with pytest.raises(RuntimeError, match="设备优化失败: backend failed"):
        optimizer.optimize_for_device("cpu", auto_detect=False)
