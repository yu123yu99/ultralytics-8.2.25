import logging
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import yolov8.optimization.exporter as exporter_module
from yolov8.optimization.exporter import ModelExporter
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


class _ExportModel:
    def __init__(self, export_result):
        self.export_result = export_result
        self.calls = []

    def export(self, **kwargs):
        self.calls.append(kwargs)
        return self.export_result


class _WarningExportModel(_ExportModel):
    def export(self, **kwargs):
        warnings.warn(
            "Converting a tensor to a Python boolean might cause the trace to be incorrect.",
            torch.jit.TracerWarning,
            stacklevel=2,
        )
        return super().export(**kwargs)


class _EnvironmentMutatingExportModel(_ExportModel):
    def __init__(self, export_result, error=None):
        super().__init__(export_result)
        self.error = error

    def export(self, **kwargs):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if self.error is not None:
            raise self.error
        return super().export(**kwargs)


def _build_exporter(model_path, export_result):
    exporter = object.__new__(ModelExporter)
    exporter.model_path = str(model_path)
    exporter.model = _ExportModel(export_result)
    exporter.config = {
        "optimization": {
            "tensorrt_device": 0,
            "tensorrt_cache": {
                "reuse_enabled": True,
                "require_runtime_fingerprint": True,
                "validate_engine_on_reuse": True,
            },
            "tensorrt_validation": {
                "minimum_engine_bytes": 1,
                "minimum_inputs": 1,
                "minimum_outputs": 1,
            }
        }
    }
    exporter.logger = logging.getLogger("test.model_exporter_contract")
    exporter._total_exports = 0
    return exporter


def _build_warning_exporter(model_path, export_result):
    exporter = _build_exporter(model_path, export_result)
    exporter.model = _WarningExportModel(export_result)
    return exporter


def test_backend_export_restores_unset_cuda_visibility(tmp_path, monkeypatch):
    exported_path = tmp_path / "model.onnx"
    exported_path.write_bytes(b"onnx")
    exporter = _build_exporter(tmp_path / "model.pt", exported_path)
    exporter.model = _EnvironmentMutatingExportModel(exported_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert exporter.export_onnx() == str(exported_path)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_backend_export_restores_cuda_visibility_after_failure(tmp_path, monkeypatch):
    exporter = _build_exporter(tmp_path / "model.pt", None)
    exporter.model = _EnvironmentMutatingExportModel(
        None,
        error=RuntimeError("backend failed"),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(RuntimeError, match="backend failed"):
        exporter.export_onnx()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_optimize_dispatches_supported_format(tmp_path):
    exported_path = tmp_path / "model.onnx"
    exported_path.write_bytes(b"onnx")
    exporter = _build_exporter(tmp_path / "model.pt", exported_path)

    result = exporter.optimize(
        "onnx",
        imgsz=320,
        dynamic=False,
        half=False,
    )

    assert result == str(exported_path)


def test_tensorrt_version_validation_tolerates_unparseable_runtime():
    ModelExporter._validate_tensorrt_version("development")


def test_secure_delivery_rejects_invalid_inputs(tmp_path):
    exporter = _build_exporter(tmp_path / "model.engine", None)

    with pytest.raises(FileNotFoundError, match="不存在"):
        exporter._secure_delivery(
            str(tmp_path / "missing.engine"),
            "tensorrt",
            "fp16",
        )

    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    with pytest.raises(ValueError, match="精度"):
        exporter._secure_delivery(str(source), "tensorrt", "mixed")


def test_secure_delivery_rejects_non_mapping_inventory(tmp_path):
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    (tmp_path / "inventory.json").write_text("[]", encoding="utf-8")
    exporter = _build_exporter(source, None)

    result = exporter._secure_delivery(str(source), "tensorrt", "fp16")

    assert result == str(source)
    assert source.is_file()


def test_secure_delivery_reports_rollback_failure(
    tmp_path,
    monkeypatch,
    caplog,
):
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    exporter = _build_exporter(source, None)
    real_replace = os.replace

    def replace_with_failures(src, dst):
        src_path = tmp_path / os.path.basename(src)
        dst_path = tmp_path / os.path.basename(dst)
        if dst_path.name == "inventory.json":
            raise OSError("inventory commit failed")
        if dst_path == source and src_path.name.startswith("model_fp16_"):
            raise OSError("rollback failed")
        return real_replace(src, dst)

    monkeypatch.setattr(exporter_module.os, "replace", replace_with_failures)

    with caplog.at_level(logging.ERROR):
        result = exporter._secure_delivery(str(source), "tensorrt", "fp16")

    assert Path(result).is_file()
    assert not source.exists()
    assert "无法回滚" in caplog.text


def test_secure_delivery_retries_transient_inventory_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    exporter = _build_exporter(source, None)
    exporter._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    real_replace = os.replace
    inventory_attempts = 0

    def transient_inventory_replace(source_path, destination_path):
        nonlocal inventory_attempts
        if Path(destination_path).name == "inventory.json":
            inventory_attempts += 1
            if inventory_attempts == 1:
                raise PermissionError("simulated sharing conflict")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(
        exporter_module.os,
        "replace",
        transient_inventory_replace,
    )

    result = Path(exporter._secure_delivery(str(source), "tensorrt", "fp16"))

    assert inventory_attempts == 2
    assert result.is_file()
    assert (tmp_path / "inventory.json").is_file()


def test_exporter_initialization_and_statistics(tmp_path, monkeypatch):
    model = object()
    config = {}
    monkeypatch.setattr(
        exporter_module,
        "load_yolo_model",
        lambda *_args, **_kwargs: model,
    )
    exporter = ModelExporter(
        str(tmp_path / "model.pt"),
        config_manager=config,
        yolo_class=object,
    )
    exporter._total_exports = 3

    assert exporter.model is model
    assert exporter.config is config
    assert exporter.get_statistics()["total_exports"] == 3


def test_export_onnx_uses_path_returned_by_backend(tmp_path):
    model_path = tmp_path / "input.pt"
    exported_path = tmp_path / "backend-selected-name.onnx"
    exported_path.write_bytes(b"onnx")
    exporter = _build_exporter(model_path, exported_path)

    result = exporter.export_onnx(imgsz=320, dynamic=False, half=False)

    assert result == str(exported_path)
    assert exporter._total_exports == 1
    assert exporter.model.calls == [
        {"format": "onnx", "imgsz": 320, "dynamic": False, "half": False}
    ]


def test_export_onnx_raises_when_backend_does_not_create_artifact(tmp_path):
    model_path = tmp_path / "input.pt"
    missing_path = tmp_path / "missing.onnx"
    exporter = _build_exporter(model_path, missing_path)

    with pytest.raises(RuntimeError, match="ONNX 导出未生成有效产物"):
        exporter.export_onnx(imgsz=320, dynamic=False, half=False)

    assert exporter._total_exports == 0


def test_export_onnx_suppresses_known_static_shape_tracer_warning(tmp_path):
    model_path = tmp_path / "input.pt"
    exported_path = tmp_path / "input.onnx"
    exported_path.write_bytes(b"onnx")
    exporter = _build_warning_exporter(model_path, exported_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exporter.export_onnx(imgsz=320, dynamic=False, half=False)

    assert not [
        item for item in caught if issubclass(item.category, torch.jit.TracerWarning)
    ]


def test_export_onnx_keeps_tracer_warning_visible_for_dynamic_export(tmp_path):
    model_path = tmp_path / "input.pt"
    exported_path = tmp_path / "input.onnx"
    exported_path.write_bytes(b"onnx")
    exporter = _build_warning_exporter(model_path, exported_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exporter.export_onnx(imgsz=320, dynamic=True, half=False)

    tracer_warnings = [
        item for item in caught if issubclass(item.category, torch.jit.TracerWarning)
    ]
    assert len(tracer_warnings) == 1


def test_export_tensorrt_uses_path_returned_by_backend(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "backend-output.engine"
    exported_path.write_bytes(b"engine")
    exporter = _build_exporter(model_path, str(exported_path))
    exporter._secure_delivery = lambda file_path, *_, **__: str(file_path)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))
    monkeypatch.setattr(
        exporter_module,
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
        exporter_module,
        "build_tensorrt_runtime_fingerprint",
        lambda *_args: SimpleNamespace(
            to_dict=lambda: {"tensorrt_version": "10.13.0"},
            cache_key="runtime-key",
        ),
    )

    result = exporter.export_tensorrt()

    assert result == str(exported_path)
    assert exporter.model.calls == [
        {
            "format": "engine",
            "imgsz": 640,
            "half": False,
            "workspace": 4,
            "device": 0,
        }
    ]


def test_export_tensorrt_forwards_int8_when_requested(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "backend-output.engine"
    exported_path.write_bytes(b"engine")
    exporter = _build_exporter(model_path, str(exported_path))
    exporter._secure_delivery = lambda file_path, *_, **__: str(file_path)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))
    monkeypatch.setattr(
        exporter_module,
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
        exporter_module,
        "build_tensorrt_runtime_fingerprint",
        lambda *_args: SimpleNamespace(
            to_dict=lambda: {"tensorrt_version": "10.13.0"},
            cache_key="runtime-key",
        ),
    )

    result = exporter.export_tensorrt(fp16=False, int8=True)

    assert result == str(exported_path)
    assert exporter.model.calls == [
        {
            "format": "engine",
            "imgsz": 640,
            "half": False,
            "workspace": 4,
            "device": 0,
            "int8": True,
        }
    ]


def test_export_tensorrt_rejects_missing_backend_artifact(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_path = tmp_path / "missing.engine"
    exporter = _build_exporter(model_path, str(missing_path))
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))

    with pytest.raises(RuntimeError, match=r"TensorRT.*有效产物"):
        exporter.export_tensorrt()


def test_export_tensorrt_rejects_incompatible_runtime_version(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exporter = _build_exporter(model_path, None)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="11.0.0"))

    with pytest.raises(RuntimeError, match=r"TensorRT 11.0.0.*不兼容"):
        exporter.export_tensorrt()

    assert exporter.model.calls == []


def test_export_tensorrt_does_not_misreport_onnx_fallback_as_engine(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exporter = _build_exporter(model_path, None)
    monkeypatch.setitem(sys.modules, "tensorrt", None)

    with pytest.raises(RuntimeError, match="未安装 tensorrt"):
        exporter.export_tensorrt()

    assert exporter.model.calls == []


def test_export_openvino_uses_directory_returned_by_backend(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "custom_openvino"
    exported_path.mkdir()
    exporter = _build_exporter(model_path, str(exported_path))
    monkeypatch.setattr(
        "yolov8.optimization.exporter.is_openvino_available", lambda: True
    )

    result = exporter.export_openvino()

    assert result == str(exported_path)
    assert exporter.model.calls == [
        {
            "format": "openvino",
            "imgsz": 640,
            "dynamic": True,
            "half": False,
        }
    ]


def test_export_openvino_rejects_missing_backend_artifact(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_path = tmp_path / "missing_openvino"
    exporter = _build_exporter(model_path, str(missing_path))
    monkeypatch.setattr(
        "yolov8.optimization.exporter.is_openvino_available", lambda: True
    )

    with pytest.raises(RuntimeError, match=r"OpenVINO.*有效产物"):
        exporter.export_openvino()


def test_export_openvino_fails_clearly_when_runtime_is_unavailable(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exporter = _build_exporter(model_path, None)
    monkeypatch.setattr(
        "yolov8.optimization.exporter.is_openvino_available", lambda: False
    )

    with pytest.raises(RuntimeError, match="OpenVINO"):
        exporter.export_openvino()


def test_export_torchscript_uses_path_returned_by_backend(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "custom.torchscript"
    exported_path.write_bytes(b"torchscript")
    exporter = _build_exporter(model_path, str(exported_path))

    result = exporter.export_torchscript()

    assert result == str(exported_path)
    assert exporter.model.calls == [
        {"format": "torchscript", "imgsz": 640, "half": False}
    ]


def test_export_torchscript_rejects_missing_backend_artifact(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_path = tmp_path / "missing.torchscript"
    exporter = _build_exporter(model_path, str(missing_path))

    with pytest.raises(RuntimeError, match=r"TorchScript.*有效产物"):
        exporter.export_torchscript()


def test_export_torchscript_fp16_uses_configured_cuda_and_validates_dtype(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "model.torchscript"
    exported_path.write_bytes(b"torchscript")
    exporter = _build_exporter(model_path, str(exported_path))

    class Config:
        def get(self, key, default=None):
            if key == "optimization.fp16_export_device":
                return "cuda:0"
            return default

    exporter.config = Config()
    validation_calls = []
    monkeypatch.setattr(
        exporter_module,
        "ensure_cuda_export_device",
        lambda device: device,
    )
    monkeypatch.setattr(
        exporter_module,
        "validate_fp16_torchscript_artifact",
        lambda path: validation_calls.append(path)
        or SimpleNamespace(fp16_parameter_count=204),
    )

    result = exporter.export_torchscript(imgsz=320, half=True)

    assert result == str(exported_path)
    assert exporter.model.calls == [
        {
            "format": "torchscript",
            "imgsz": 320,
            "half": True,
            "device": 0,
        }
    ]
    assert validation_calls == [exported_path]


def test_export_torchscript_fp16_rejects_backend_precision_downgrade(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    exported_path = tmp_path / "model.torchscript"
    exported_path.write_bytes(b"torchscript")
    exporter = _build_exporter(model_path, str(exported_path))
    monkeypatch.setattr(
        exporter_module,
        "ensure_cuda_export_device",
        lambda device: device,
    )
    monkeypatch.setattr(
        exporter_module,
        "validate_fp16_torchscript_artifact",
        lambda _path: (_ for _ in ()).throw(
            RuntimeError("backend returned float32")
        ),
    )

    with pytest.raises(RuntimeError, match="float32"):
        exporter.export_torchscript(
            imgsz=320,
            half=True,
            device=0,
        )

    assert exporter._total_exports == 0
