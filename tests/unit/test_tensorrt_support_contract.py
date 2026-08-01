import sys
from types import SimpleNamespace

from yolov8.core import tensorrt_support as support_module
from yolov8.core.tensorrt_support import TensorRTExporter, TensorRTPredictor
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
    monkeypatch.setattr(
        model_exporter_module,
        "validate_tensorrt_engine",
        lambda *_args: SimpleNamespace(
            input_count=1,
            output_count=1,
            dynamic_input_count=0,
            serialized_size_bytes=1024,
            runtime_version="10.13.0",
        ),
    )
    monkeypatch.setattr(
        model_exporter_module,
        "build_tensorrt_runtime_fingerprint",
        lambda *_args: SimpleNamespace(
            to_dict=lambda: {"tensorrt_version": "10.13.0"},
            cache_key="runtime-key",
        ),
    )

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


def test_auto_backend_rejects_incompatible_engine_before_selection(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    engine_path = model_path.with_suffix(".engine")
    engine_path.write_bytes(b"incompatible")
    onnx_path = model_path.with_suffix(".onnx")
    onnx_path.write_bytes(b"onnx")
    config = {"prediction.tensorrt.enabled": True}

    monkeypatch.setattr(
        support_module,
        "_validate_engine_for_runtime",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("version mismatch")),
    )
    assert support_module.auto_select_backend(str(model_path), config) == "onnx"

    monkeypatch.setattr(
        support_module,
        "_validate_engine_for_runtime",
        lambda *_args: None,
    )
    assert support_module.auto_select_backend(str(model_path), config) == "tensorrt"


def test_tensorrt_predictor_uses_runtime_and_releases_it(tmp_path, monkeypatch):
    engine_path = tmp_path / "model.engine"
    engine_path.write_bytes(b"engine")
    config = {"prediction.device": "cpu"}

    class Runtime:
        def __init__(self):
            self.load_calls = []
            self.predict_calls = []
            self.closed = False

        def load(self, path):
            self.load_calls.append(path)

        def predict(self, source=None, **kwargs):
            self.predict_calls.append((source, kwargs))
            return ["result"]

        def close(self):
            self.closed = True

        release = close

    runtime = Runtime()
    monkeypatch.setattr(
        support_module,
        "_validate_engine_for_runtime",
        lambda *_args: None,
    )
    predictor = TensorRTPredictor(
        str(engine_path),
        config_manager=config,
        runtime_factory=lambda runtime_config: (
            runtime
            if runtime_config is config
            else raise_unexpected_runtime_config()
        ),
    )

    assert predictor.predict("image.jpg", conf=0.3, iou=0.5) == ["result"]
    assert runtime.load_calls == [str(engine_path)]
    assert runtime.predict_calls == [
        ("image.jpg", {"conf": 0.3, "iou": 0.5, "verbose": False})
    ]

    predictor.close()
    assert runtime.closed is True
    assert predictor.model is None


def raise_unexpected_runtime_config():
    raise AssertionError("unexpected runtime config")
