import json
from pathlib import Path

import pytest

from yolov8.utils.system import accelerated_runtime_diagnostics as diagnostics


def _request(tmp_path: Path) -> diagnostics.AcceleratedRuntimeDiagnosticRequest:
    onnx_model = tmp_path / "model.onnx"
    tensorrt_engine = tmp_path / "model.engine"
    onnx_model.write_bytes(b"onnx")
    tensorrt_engine.write_bytes(b"engine")
    return diagnostics.AcceleratedRuntimeDiagnosticRequest(
        onnx_model=onnx_model,
        tensorrt_engine=tensorrt_engine,
        report_path=tmp_path / "report.json",
        device_index=0,
        onnx_input_size=320,
        tensorrt_input_size=640,
    )


def test_accelerated_runtime_diagnostics_runs_all_checks(monkeypatch, tmp_path):
    request = _request(tmp_path)
    monkeypatch.setattr(
        diagnostics,
        "_check_pytorch_cuda",
        lambda _request: {"device": "cuda:0"},
    )
    monkeypatch.setattr(
        diagnostics,
        "_check_onnxruntime_cuda",
        lambda _request: {"provider": "CUDAExecutionProvider"},
    )
    monkeypatch.setattr(
        diagnostics,
        "_check_tensorrt_inference",
        lambda _request: {"batches": 1},
    )

    payload = diagnostics.run_accelerated_runtime_diagnostics(request)

    assert payload["passed"] is True
    assert [check["name"] for check in payload["checks"]] == [
        "pytorch_cuda",
        "onnxruntime_cuda",
        "tensorrt_inference",
    ]
    assert all(check["passed"] for check in payload["checks"])


def test_accelerated_runtime_diagnostics_keeps_independent_failures(
    monkeypatch,
    tmp_path,
):
    request = _request(tmp_path)
    monkeypatch.setattr(
        diagnostics,
        "_check_pytorch_cuda",
        lambda _request: {"device": "cuda:0"},
    )

    def fail_onnx(_request):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(diagnostics, "_check_onnxruntime_cuda", fail_onnx)
    monkeypatch.setattr(
        diagnostics,
        "_check_tensorrt_inference",
        lambda _request: {"batches": 1},
    )

    payload = diagnostics.run_accelerated_runtime_diagnostics(request)

    assert payload["passed"] is False
    assert payload["checks"][1] == {
        "name": "onnxruntime_cuda",
        "passed": False,
        "error_type": "RuntimeError",
        "error": "provider unavailable",
    }
    assert payload["checks"][2]["passed"] is True


def test_accelerated_runtime_diagnostic_request_validates_inputs(tmp_path):
    request = diagnostics.AcceleratedRuntimeDiagnosticRequest(
        onnx_model=tmp_path / "missing.onnx",
        tensorrt_engine=tmp_path / "missing.engine",
        report_path=tmp_path / "report.json",
        device_index=0,
        onnx_input_size=320,
        tensorrt_input_size=640,
    )

    with pytest.raises(FileNotFoundError, match="ONNX model"):
        request.validate()


def test_write_diagnostic_report_publishes_json_atomically(tmp_path):
    report_path = tmp_path / "reports" / "runtime.json"

    diagnostics.write_diagnostic_report(
        report_path,
        {"schema_version": 1, "passed": True, "checks": []},
    )

    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is True
    assert not (report_path.parent / f".{report_path.name}.tmp").exists()


def test_tensorrt_diagnostic_uses_runtime_device_and_releases(tmp_path):
    request = _request(tmp_path)

    class Runtime:
        def __init__(self):
            self.load_calls = []
            self.predict_calls = []
            self.released = False

        def load(self, path, *, device=None):
            self.load_calls.append((path, device))

        def predict(self, source, **kwargs):
            self.predict_calls.append((source.shape, kwargs))
            return [type("Result", (), {"boxes": []})()]

        def release(self):
            self.released = True

    runtime = Runtime()
    result = diagnostics._check_tensorrt_inference(
        request,
        runtime_factory=lambda config: (
            runtime if config is None else pytest.fail("unexpected config")
        ),
    )

    assert runtime.load_calls == [
        (str(request.tensorrt_engine), "cuda:0")
    ]
    assert runtime.predict_calls == [
        ((640, 640, 3), {"imgsz": 640, "verbose": False})
    ]
    assert result["result_batches"] == 1
    assert runtime.released is True
