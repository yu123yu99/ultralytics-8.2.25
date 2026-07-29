from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import yolov8.optimization.edge_optimizer as edge_module
from yolov8.optimization.edge_optimizer import EdgeOptimizer


def _results(value):
    return SimpleNamespace(results_dict={"metrics/mAP50(B)": value})


def test_edge_optimizer_initialization_and_verified_quantization(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    artifact = tmp_path / "model_int8.onnx"
    artifact.write_bytes(b"onnx")
    calls = []
    logger = logging.getLogger("test.edge_optimizer")
    config = object()

    class Optimizer:
        def __init__(self, *args, **kwargs):
            calls.append(("init", args, kwargs))

        def quantize_int8(self, **kwargs):
            calls.append(("quantize", kwargs))
            return str(artifact)

    optimizer = EdgeOptimizer(
        source,
        logger=logger,
        config_manager=config,
        optimizer_factory=Optimizer,
    )

    assert optimizer.quantize_int8("data.yaml", imgsz=320) == str(artifact)
    assert calls == [
        (
            "init",
            (str(source),),
            {
                "logger": logger,
                "config_manager": config,
            },
        ),
        (
            "quantize",
            {
                "imgsz": 320,
                "calibration_data": "data.yaml",
            },
        ),
    ]


@pytest.mark.parametrize(
    ("backend_result", "message"),
    [
        (True, "未返回有效"),
        ("missing.onnx", "未生成有效"),
        ("model.pt", "未生成有效"),
    ],
)
def test_edge_optimizer_rejects_invalid_backend_artifacts(
    tmp_path: Path,
    backend_result,
    message,
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"model")

    class Optimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def quantize_int8(self, **_kwargs):
            return backend_result

    optimizer = EdgeOptimizer(source, optimizer_factory=Optimizer)

    with pytest.raises(RuntimeError, match=message):
        optimizer.quantize_int8("data.yaml")


def test_edge_optimizer_rejects_original_model_and_resolution_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.onnx"
    source.write_bytes(b"model")

    class Optimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def quantize_int8(self, **_kwargs):
            return str(source)

    optimizer = EdgeOptimizer(source, optimizer_factory=Optimizer)
    with pytest.raises(RuntimeError, match="返回了原模型"):
        optimizer.quantize_int8("data.yaml")

    real_resolve = Path.resolve

    def failing_resolve(path, *args, **kwargs):
        if path == source:
            raise OSError("resolve denied")
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", failing_resolve)
    with pytest.raises(RuntimeError, match="无法验证"):
        optimizer.quantize_int8("data.yaml")


@pytest.mark.parametrize("data_cfg", ["", "   ", None, object()])
def test_edge_optimizer_requires_calibration_path(tmp_path: Path, data_cfg) -> None:
    class Optimizer:
        def __init__(self, *_args, **_kwargs):
            pass

    optimizer = EdgeOptimizer(tmp_path / "model.pt", optimizer_factory=Optimizer)

    with pytest.raises(ValueError, match="必须提供"):
        optimizer.quantize_int8(data_cfg)


def test_edge_optimizer_quant_loss_reports_drop_and_improvement() -> None:
    optimizer = object.__new__(EdgeOptimizer)

    assert optimizer.analyze_quant_loss(_results(0.8), _results(0.6)) == {
        "fp32_map": 0.8,
        "int8_map": 0.6,
        "absolute_map_drop": pytest.approx(0.2),
        "precision_loss_pct": pytest.approx(25.0),
    }
    improvement = optimizer.analyze_quant_loss(_results(0.8), _results(0.9))
    assert improvement["absolute_map_drop"] == pytest.approx(-0.1)
    assert improvement["precision_loss_pct"] == pytest.approx(-12.5)


@pytest.mark.parametrize(
    ("fp32", "int8", "error"),
    [
        (SimpleNamespace(), _results(0.5), TypeError),
        (SimpleNamespace(results_dict={}), _results(0.5), KeyError),
        (_results(True), _results(0.5), ValueError),
        (_results("bad"), _results(0.5), ValueError),
        (_results(float("nan")), _results(0.5), ValueError),
        (_results(1.1), _results(0.5), ValueError),
        (_results(0.5), _results(-0.1), ValueError),
        (_results(0.0), _results(0.0), ValueError),
    ],
)
def test_edge_optimizer_quant_loss_rejects_invalid_metrics(fp32, int8, error) -> None:
    optimizer = object.__new__(EdgeOptimizer)

    with pytest.raises(error):
        optimizer.analyze_quant_loss(fp32, int8)


def test_run_edge_optimization_delegates(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class Optimizer:
        def __init__(self, model_path):
            calls.append(("init", model_path))

        def quantize_int8(self, data_cfg, *, imgsz):
            calls.append(("quantize", data_cfg, imgsz))
            return "model_int8.onnx"

    monkeypatch.setattr(edge_module, "EdgeOptimizer", Optimizer)

    assert edge_module.run_edge_optimization(
        tmp_path / "model.pt",
        "data.yaml",
        imgsz=320,
    ) == "model_int8.onnx"
    assert calls == [
        ("init", tmp_path / "model.pt"),
        ("quantize", "data.yaml", 320),
    ]
