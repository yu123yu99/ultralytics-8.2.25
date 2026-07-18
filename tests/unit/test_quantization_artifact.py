from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest

from yolov8.optimization.quantization_artifact import (
    validate_quantized_onnx_artifact,
)


def _mock_onnx_graph(monkeypatch, *op_types: str) -> None:
    model = SimpleNamespace(
        graph=SimpleNamespace(
            node=[SimpleNamespace(op_type=op_type) for op_type in op_types],
        )
    )
    monkeypatch.setattr(onnx, "load", lambda _path: model)
    monkeypatch.setattr(onnx.checker, "check_model", lambda _model: None)


@pytest.mark.parametrize(
    ("mode", "op_types", "expected_count"),
    [
        ("static", ("QuantizeLinear", "DequantizeLinear"), 1),
        ("dynamic", ("DynamicQuantizeLinear", "MatMulInteger"), 2),
    ],
)
def test_quantized_artifact_accepts_real_quantization_nodes(
    tmp_path: Path,
    monkeypatch,
    mode,
    op_types,
    expected_count,
) -> None:
    artifact_path = tmp_path / "model.onnx"
    artifact_path.write_bytes(b"onnx")
    _mock_onnx_graph(monkeypatch, *op_types)

    artifact = validate_quantized_onnx_artifact(
        artifact_path,
        mode=mode,
    )

    assert artifact.path == artifact_path
    assert artifact.mode == mode
    assert artifact.quantized_node_count == expected_count


@pytest.mark.parametrize(
    ("mode", "op_types", "message"),
    [
        ("static", ("QuantizeLinear",), "QDQ"),
        ("dynamic", ("Conv", "Relu"), "未量化任何"),
    ],
)
def test_quantized_artifact_rejects_unquantized_graph(
    tmp_path: Path,
    monkeypatch,
    mode,
    op_types,
    message,
) -> None:
    artifact_path = tmp_path / "model.onnx"
    artifact_path.write_bytes(b"onnx")
    _mock_onnx_graph(monkeypatch, *op_types)

    with pytest.raises(RuntimeError, match=message):
        validate_quantized_onnx_artifact(artifact_path, mode=mode)


def test_quantized_artifact_rejects_missing_invalid_and_unknown_mode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with pytest.raises(RuntimeError, match="未生成"):
        validate_quantized_onnx_artifact(
            tmp_path / "missing.onnx",
            mode="static",
        )

    artifact_path = tmp_path / "model.onnx"
    artifact_path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="unsupported"):
        validate_quantized_onnx_artifact(
            artifact_path,
            mode="unknown",
        )

    monkeypatch.setattr(
        onnx,
        "load",
        lambda _path: (_ for _ in ()).throw(ValueError("invalid graph")),
    )
    with pytest.raises(RuntimeError, match="产物无效"):
        validate_quantized_onnx_artifact(artifact_path, mode="static")


def test_quantized_artifact_reports_missing_onnx_dependency(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact_path = tmp_path / "model.onnx"
    artifact_path.write_bytes(b"onnx")
    real_import = builtins.__import__

    def import_without_onnx(name, *args, **kwargs):
        if name == "onnx":
            raise ImportError("onnx unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_onnx)

    with pytest.raises(RuntimeError, match="需要安装 onnx"):
        validate_quantized_onnx_artifact(artifact_path, mode="static")
