import json
import logging
import os
from pathlib import Path

import pytest

from yolov8 import model_optimizer as entrypoint
from yolov8.optimization import exporter as exporter_module
from yolov8.optimization import optimizer as optimizer_module
from yolov8.optimization.base import load_yolo_model
from yolov8.optimization.export_request import (
    ModelExportRequest,
    validate_export_artifact,
)
from yolov8.optimization.exporter import ModelExporter


class _FakeOptimizer:
    instances = []
    artifact: Path

    def __init__(self, model_path, *, yolo_class):
        self.model_path = model_path
        self.yolo_class = yolo_class
        self.calls = []
        self.__class__.instances.append(self)

    def export(self, *, format, **kwargs):
        self.calls.append((format, kwargs))
        return str(self.artifact)


def test_optimize_model_maps_format_once_and_validates_artifact(tmp_path, monkeypatch):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    _FakeOptimizer.instances = []
    _FakeOptimizer.artifact = artifact
    monkeypatch.setattr(entrypoint, "ModelOptimizer", _FakeOptimizer)

    result = entrypoint.optimize_model(str(source), format="onnx", fp16=True, imgsz=320)

    assert result == str(artifact.resolve())
    assert _FakeOptimizer.instances[0].calls == [("onnx", {"half": True, "imgsz": 320})]


def test_optimize_model_maps_tensorrt_precision_flags(tmp_path, monkeypatch):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.engine"
    artifact.write_bytes(b"engine")
    _FakeOptimizer.instances = []
    _FakeOptimizer.artifact = artifact
    monkeypatch.setattr(entrypoint, "ModelOptimizer", _FakeOptimizer)

    entrypoint.optimize_model(str(source), format="tensorrt", int8=True)

    assert _FakeOptimizer.instances[0].calls == [
        ("engine", {"int8": True, "fp16": False})
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"format": "onnx", "int8": True}, "暂不支持 INT8"),
        ({"format": "engine", "int8": True, "fp16": True}, "互斥"),
        ({"format": "bad-format"}, "不支持的导出格式"),
    ],
)
def test_export_request_rejects_incompatible_options(tmp_path, kwargs, message):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")

    with pytest.raises(ValueError, match=message):
        entrypoint.optimize_model(str(source), **kwargs)


def test_export_request_rejects_missing_and_non_pytorch_sources(tmp_path):
    with pytest.raises(FileNotFoundError, match="不存在"):
        ModelExportRequest.create(tmp_path / "missing.pt", export_format="onnx")

    source = tmp_path / "model.onnx"
    source.write_bytes(b"onnx")
    with pytest.raises(ValueError, match=r"仅支持 PyTorch \.pt"):
        ModelExportRequest.create(source, export_format="onnx")


def test_validate_export_artifact_rejects_missing_backend_result(tmp_path):
    with pytest.raises(RuntimeError, match="未生成有效产物"):
        validate_export_artifact(tmp_path / "missing.onnx")


def test_load_yolo_model_never_falls_back_to_magic_mock():
    class MissingModelLoader:
        def __init__(self, _model_path):
            raise FileNotFoundError("missing model")

    with pytest.raises(FileNotFoundError, match="missing model"):
        load_yolo_model("missing.pt", yolo_class=MissingModelLoader)


def test_model_optimizer_reuses_loaded_model_for_exporter(monkeypatch):
    loaded_model = object()
    captured = {}

    class Exporter:
        def __init__(self, model_path, **kwargs):
            captured["model_path"] = model_path
            captured.update(kwargs)

    monkeypatch.setattr(optimizer_module, "ModelExporter", Exporter)
    optimizer = object.__new__(optimizer_module.ModelOptimizer)
    optimizer.model_path = "model.pt"
    optimizer.logger = logging.getLogger("test.optimizer.reuse")
    optimizer.config = None
    optimizer.yolo_class = None
    optimizer.model = loaded_model
    optimizer._exporter = None

    assert optimizer.exporter is not None
    assert captured["model_instance"] is loaded_model


def _build_exporter(model_path: Path) -> ModelExporter:
    exporter = object.__new__(ModelExporter)
    exporter.model_path = str(model_path)
    exporter.config = None
    exporter.logger = logging.getLogger("test.optimizer.delivery")
    exporter._total_exports = 0
    return exporter


def test_exporter_rejects_unknown_format(tmp_path):
    exporter = _build_exporter(tmp_path / "model.pt")

    with pytest.raises(ValueError, match="不支持的导出格式"):
        exporter.optimize("invalid")


def test_secure_delivery_writes_int8_inventory_atomically(tmp_path):
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    exporter = _build_exporter(source)

    result = Path(
        exporter._secure_delivery(
            str(source),
            "tensorrt",
            "int8",
            artifact_metadata={"runtime_fingerprint_key": "runtime-key"},
        )
    )

    assert result.is_file()
    assert "_int8_" in result.name
    inventory = json.loads((tmp_path / "inventory.json").read_text(encoding="utf-8"))
    assert inventory[result.name]["precision"] == "int8"
    assert inventory[result.name]["sha256"]
    assert inventory[result.name]["artifact_metadata"] == {
        "runtime_fingerprint_key": "runtime-key"
    }
    assert not list(tmp_path.glob(".inventory.json.*.tmp"))


def test_secure_delivery_rolls_back_model_when_inventory_commit_fails(
    tmp_path, monkeypatch
):
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    exporter = _build_exporter(source)
    real_replace = os.replace
    calls = []

    def replace_with_inventory_failure(src, dst):
        calls.append((Path(src), Path(dst)))
        if Path(dst).name == "inventory.json":
            raise OSError("inventory disk failure")
        return real_replace(src, dst)

    monkeypatch.setattr(exporter_module.os, "replace", replace_with_inventory_failure)

    result = Path(exporter._secure_delivery(str(source), "tensorrt", "fp16"))

    assert result == source
    assert source.read_bytes() == b"engine"
    assert not (tmp_path / "inventory.json").exists()
    assert len(calls) == 3


def test_secure_delivery_preserves_source_when_existing_inventory_is_corrupt(tmp_path):
    source = tmp_path / "model.engine"
    source.write_bytes(b"engine")
    (tmp_path / "inventory.json").write_text("not-json", encoding="utf-8")
    exporter = _build_exporter(source)

    result = Path(exporter._secure_delivery(str(source), "tensorrt", "fp32"))

    assert result == source
    assert source.is_file()
    assert (tmp_path / "inventory.json").read_text(encoding="utf-8") == "not-json"
