from __future__ import annotations

import builtins
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import yolov8.optimization.quantizer as quantizer_module
from yolov8.optimization.quantizer import ModelQuantizer
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


def _bare_quantizer(tmp_path: Path) -> ModelQuantizer:
    quantizer = object.__new__(ModelQuantizer)
    quantizer.model_path = str(tmp_path / "model.pt")
    quantizer.logger = logging.getLogger("test.model_quantizer.runtime")
    quantizer.config = None
    quantizer.model = object()
    quantizer._total_quantizations = 0
    quantizer._total_operations = 0
    quantizer._total_operation_time = 0.0
    return quantizer


def test_quantizer_initialization_reuses_injected_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model = object()
    config = {}
    monkeypatch.setattr(
        quantizer_module,
        "load_yolo_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("model should be reused")
        ),
    )

    quantizer = ModelQuantizer(
        str(tmp_path / "model.pt"),
        config_manager=config,
        model_instance=model,
    )

    assert quantizer.model is model
    assert quantizer.config is config


def test_quantizer_initialization_loads_model_when_not_injected(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model = object()
    calls = []
    monkeypatch.setattr(
        quantizer_module,
        "load_yolo_model",
        lambda *args: calls.append(args) or model,
    )

    quantizer = ModelQuantizer(
        str(tmp_path / "model.pt"),
        yolo_class=object,
    )

    assert quantizer.model is model
    assert calls[0][2] is object


def test_quantizer_optimize_dispatches_all_supported_modes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    quantizer = _bare_quantizer(tmp_path)
    calls = []
    for mode, method_name in (
        ("int8", "quantize_int8"),
        ("fp16", "quantize_fp16"),
        ("dynamic", "dynamic_quantization"),
        ("static", "static_quantization"),
    ):
        monkeypatch.setattr(
            quantizer,
            method_name,
            lambda mode=mode, **kwargs: calls.append((mode, kwargs)) or mode,
        )

    for mode in ("int8", "fp16", "dynamic", "static"):
        assert quantizer.optimize(mode, value=1) == mode
    with pytest.raises(ValueError, match="不支持"):
        quantizer.optimize("unknown")

    assert calls == [
        ("int8", {"value": 1}),
        ("fp16", {"value": 1}),
        ("dynamic", {"value": 1}),
        ("static", {"value": 1}),
    ]


def test_quantizer_fp16_success_and_statistics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    quantizer = _bare_quantizer(tmp_path)
    artifact = tmp_path / "model.torchscript"
    artifact.write_bytes(b"torchscript")

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_torchscript(self, **kwargs):
            assert kwargs == {"imgsz": 320, "half": True}
            return str(artifact)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )

    assert quantizer.quantize_fp16(imgsz=320) == str(artifact)
    assert quantizer.get_statistics()["total_quantizations"] == 1


def test_quantizer_reports_missing_onnxruntime_and_cleans_temp_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    quantizer = _bare_quantizer(tmp_path)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            return str(onnx_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )
    real_import = builtins.__import__

    def import_without_ort_quantization(name, *args, **kwargs):
        if name == "onnxruntime.quantization":
            raise ImportError("quantization unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(
        builtins,
        "__import__",
        import_without_ort_quantization,
    )

    with pytest.raises(RuntimeError, match="onnxruntime"):
        quantizer.quantize_int8(imgsz=320)
    assert list(tmp_path.glob(".model_int8_*.onnx")) == []


def test_quantizer_rejects_unquantized_output_without_replacing_final(
    tmp_path: Path,
    monkeypatch,
) -> None:
    quantizer = _bare_quantizer(tmp_path)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            return str(onnx_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )
    monkeypatch.setattr(
        "onnxruntime.quantization.quantize_dynamic",
        lambda _source, destination, **_kwargs: Path(destination).write_bytes(
            b"copy"
        ),
    )
    monkeypatch.setattr(
        quantizer_module,
        "validate_quantized_onnx_artifact",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("no quantized operators")
        ),
    )

    with pytest.raises(RuntimeError, match="no quantized operators"):
        quantizer.quantize_int8(imgsz=320)

    assert not (tmp_path / "model_int8.onnx").exists()
    assert list(tmp_path.glob(".model_int8_*.onnx")) == []


def test_quantizer_commit_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    quantizer = _bare_quantizer(tmp_path)
    quantizer._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            return str(onnx_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )
    monkeypatch.setattr(
        "onnxruntime.quantization.quantize_dynamic",
        lambda _source, destination, **_kwargs: Path(destination).write_bytes(
            b"quantized"
        ),
    )
    monkeypatch.setattr(
        quantizer_module,
        "validate_quantized_onnx_artifact",
        lambda *_args, **_kwargs: SimpleNamespace(quantized_node_count=1),
    )
    real_replace = os.replace
    replace_attempts = 0
    real_unlink = Path.unlink
    unlink_attempts = 0

    def transient_replace(source, destination):
        nonlocal replace_attempts
        replace_attempts += 1
        if replace_attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    def transient_unlink(path, *args, **kwargs):
        nonlocal unlink_attempts
        unlink_attempts += 1
        if unlink_attempts == 1:
            raise PermissionError("simulated temporary cleanup conflict")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(quantizer_module.os, "replace", transient_replace)
    monkeypatch.setattr(Path, "unlink", transient_unlink)

    result = Path(quantizer.quantize_int8(imgsz=320))

    assert replace_attempts == 2
    assert unlink_attempts == 2
    assert result.read_bytes() == b"quantized"
