import sys
from types import SimpleNamespace

from yolov8.core.tensorrt_support import TensorRTExporter
from yolov8.optimization import exporter as model_exporter_module


class _FakeYoloModel:
    def __init__(self, export_result):
        self.export_result = export_result
        self.calls = []

    def export(self, **kwargs):
        self.calls.append(kwargs)
        return self.export_result


def _patch_tensorrt_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))


def test_tensorrt_exporter_materializes_requested_output_path(tmp_path, monkeypatch):
    _patch_tensorrt_runtime(monkeypatch)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    backend_engine = tmp_path / "backend-selected.engine"
    backend_engine.write_bytes(b"engine")
    requested_output = tmp_path / "requested.engine"
    fake_model = _FakeYoloModel(str(backend_engine))

    monkeypatch.setattr("ultralytics.YOLO", lambda _: fake_model)
    monkeypatch.setattr(model_exporter_module, "load_yolo_model", lambda *_args, **_kwargs: fake_model)

    exporter = TensorRTExporter()

    assert exporter.export(
        model_path=str(model_path),
        output_path=str(requested_output),
        precision="fp16",
        workspace_gb=2,
        batch_size=1,
        img_size=(320, 320),
    )
    assert requested_output.read_bytes() == b"engine"


def test_tensorrt_exporter_returns_false_for_missing_backend_artifact(tmp_path, monkeypatch):
    _patch_tensorrt_runtime(monkeypatch)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_engine = tmp_path / "missing.engine"
    requested_output = tmp_path / "requested.engine"
    fake_model = _FakeYoloModel(str(missing_engine))

    monkeypatch.setattr("ultralytics.YOLO", lambda _: fake_model)
    monkeypatch.setattr(model_exporter_module, "load_yolo_model", lambda *_args, **_kwargs: fake_model)

    exporter = TensorRTExporter()

    assert not exporter.export(
        model_path=str(model_path),
        output_path=str(requested_output),
        precision="fp16",
        workspace_gb=2,
        batch_size=1,
        img_size=(320, 320),
    )
    assert not requested_output.exists()
