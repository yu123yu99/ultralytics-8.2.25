from __future__ import annotations

from pathlib import Path

import pytest

from yolov8.gui.widgets.quantize_page_helpers import _QuantizeThread


@pytest.mark.parametrize(
    ("quant_type", "expected_call"),
    [
        (
            "int8",
            {
                "method": "int8",
                "imgsz": 320,
                "calibration_data": "data.yaml",
            },
        ),
        (
            "fp16",
            {
                "method": "fp16",
                "imgsz": 320,
            },
        ),
    ],
)
def test_quantize_thread_forwards_real_backend_request(
    tmp_path: Path,
    quant_type,
    expected_call,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    artifact = tmp_path / f"model_{quant_type}.onnx"
    artifact.write_bytes(b"artifact")
    calls = []

    class Optimizer:
        def __init__(self, model_path):
            calls.append({"method": "init", "model_path": model_path})

        def quantize_int8(self, *, imgsz, calibration_data):
            calls.append(
                {
                    "method": "int8",
                    "imgsz": imgsz,
                    "calibration_data": calibration_data,
                }
            )
            return str(artifact)

        def quantize_fp16(self, *, imgsz):
            calls.append({"method": "fp16", "imgsz": imgsz})
            return str(artifact)

    errors = []
    results = []
    progress = []
    thread = _QuantizeThread(
        str(source),
        quant_type,
        320,
        calibration_data="data.yaml",
        optimizer_factory=Optimizer,
    )
    thread.error_occurred.connect(errors.append)
    thread.result_ready.connect(results.append)
    thread.progress_changed.connect(lambda value, text: progress.append((value, text)))

    thread.run()

    assert errors == []
    assert results == [str(artifact)]
    assert calls[1] == expected_call
    assert progress[-1][0] == 100


@pytest.mark.parametrize(
    ("quant_type", "result_kind", "message"),
    [
        ("hybrid", "artifact", "不支持的量化类型"),
        ("int8", "source", "返回了原模型"),
        ("int8", "missing", "未生成有效文件"),
        ("int8", "boolean", "未返回有效产物路径"),
    ],
)
def test_quantize_thread_rejects_fake_success(
    tmp_path: Path,
    quant_type,
    result_kind,
    message,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    artifact = tmp_path / "model_int8.onnx"
    if result_kind == "artifact":
        artifact.write_bytes(b"artifact")
    results = {
        "artifact": str(artifact),
        "source": str(source),
        "missing": str(tmp_path / "missing.onnx"),
        "boolean": True,
    }

    class Optimizer:
        def __init__(self, _model_path):
            pass

        def quantize_int8(self, **_kwargs):
            return results[result_kind]

    errors = []
    outputs = []
    thread = _QuantizeThread(
        str(source),
        quant_type,
        320,
        optimizer_factory=Optimizer,
    )
    thread.error_occurred.connect(errors.append)
    thread.result_ready.connect(outputs.append)

    thread.run()

    assert outputs == []
    assert len(errors) == 1
    assert message in errors[0]


def test_quantize_thread_uses_default_optimizer_factory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    artifact = tmp_path / "model.torchscript"
    artifact.write_bytes(b"artifact")

    class Optimizer:
        def __init__(self, model_path):
            assert model_path == str(source)

        def quantize_fp16(self, *, imgsz):
            assert imgsz == 416
            return str(artifact)

    monkeypatch.setattr(
        "yolov8.optimization.optimizer.ModelOptimizer",
        Optimizer,
    )
    errors = []
    results = []
    thread = _QuantizeThread(str(source), "fp16", 416)
    thread.error_occurred.connect(errors.append)
    thread.result_ready.connect(results.append)

    thread.run()

    assert errors == []
    assert results == [str(artifact)]


def test_quantize_thread_reports_artifact_resolution_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"artifact")
    real_resolve = Path.resolve

    class Optimizer:
        def __init__(self, _model_path):
            pass

        def quantize_int8(self, **_kwargs):
            return str(artifact)

    def failing_resolve(path, *args, **kwargs):
        if path == artifact:
            raise OSError("resolve denied")
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", failing_resolve)
    errors = []
    thread = _QuantizeThread(
        str(source),
        "int8",
        320,
        optimizer_factory=Optimizer,
    )
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert len(errors) == 1
    assert "无法验证量化产物" in errors[0]
