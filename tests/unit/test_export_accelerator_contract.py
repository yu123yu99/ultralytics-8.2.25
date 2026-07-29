import sys
from types import SimpleNamespace

import pytest

from yolov8.optimization import export_accelerator
from yolov8.optimization import exporter as model_exporter_module


class _FakeYoloModel:
    def __init__(self, export_result):
        self.export_result = export_result

    def export(self, **kwargs):
        return self.export_result


def test_export_accelerator_tensorrt_rejects_missing_backend_artifact(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_engine = tmp_path / "missing.engine"

    monkeypatch.setattr(export_accelerator.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))
    monkeypatch.setattr(export_accelerator, "YOLO", lambda _: _FakeYoloModel(str(missing_engine)))
    monkeypatch.setattr(
        model_exporter_module,
        "load_yolo_model",
        lambda *_args, **_kwargs: _FakeYoloModel(str(missing_engine)),
    )

    accelerator = export_accelerator.ExportAccelerator(str(model_path))

    with pytest.raises(RuntimeError, match="TensorRT"):
        accelerator.export_tensorrt(imgsz=320)


def test_export_accelerator_openvino_rejects_missing_backend_artifact(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_openvino_dir = tmp_path / "missing_openvino"

    monkeypatch.setattr(export_accelerator, "YOLO", lambda _: _FakeYoloModel(str(missing_openvino_dir)))
    monkeypatch.setattr(model_exporter_module, "is_openvino_available", lambda: True)
    monkeypatch.setattr(
        model_exporter_module,
        "load_yolo_model",
        lambda *_args, **_kwargs: _FakeYoloModel(str(missing_openvino_dir)),
    )

    accelerator = export_accelerator.ExportAccelerator(str(model_path))

    with pytest.raises(RuntimeError, match="OpenVINO"):
        accelerator.export_openvino(imgsz=320)
