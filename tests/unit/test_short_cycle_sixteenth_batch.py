from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest


def test_depth_exporter_validates_inputs_and_isolates_progress_failures(
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import (
        DepthModelExporter,
        _safe_model_name,
    )

    def failing_progress(_message: str, _percent: int) -> None:
        raise RuntimeError("progress failed")

    exporter = DepthModelExporter(
        export_dir=str(tmp_path),
        progress_cb=failing_progress,
    )

    exporter._notify_progress("ignored", 5)
    with pytest.raises(ValueError, match="input_size"):
        exporter.export_onnx(object(), input_size=(0, 384))

    assert _safe_model_name("../nested/depth_model.pt") == "depth_model"
    with pytest.raises(ValueError, match="model_name"):
        _safe_model_name("..")


def test_depth_exporter_exports_onnx_with_parameterless_model_and_safe_name(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.device = None

        def to(self, device: str):
            self.device = device
            return self

    class FakeOnnx:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def export(self, model, dummy_input, path: str, **kwargs) -> None:
            self.calls.append(
                {
                    "model": model,
                    "dummy_input": dummy_input,
                    "path": path,
                    "kwargs": kwargs,
                }
            )
            Path(path).write_bytes(b"onnx")

    class ParameterlessModel:
        def __init__(self) -> None:
            self.eval_called = False

        def parameters(self):
            return iter(())

        def eval(self) -> None:
            self.eval_called = True

    fake_onnx = FakeOnnx()
    fake_torch = types.SimpleNamespace(
        zeros=lambda *shape: FakeTensor(shape),
        onnx=fake_onnx,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    progress: list[tuple[str, int]] = []
    model = ParameterlessModel()

    exporter = DepthModelExporter(
        export_dir=str(tmp_path),
        progress_cb=lambda msg, pct: progress.append((msg, pct)),
    )
    onnx_path = exporter.export_onnx(
        model,
        input_size=("2", "3"),
        model_name="../depth_model.pt",
        opset="bad",
    )

    assert onnx_path == tmp_path / "depth_model.onnx"
    assert onnx_path.read_bytes() == b"onnx"
    assert model.eval_called is True
    assert fake_onnx.calls[0]["dummy_input"].shape == (1, 3, 2, 3)
    assert fake_onnx.calls[0]["dummy_input"].device == "cpu"
    assert fake_onnx.calls[0]["kwargs"]["opset_version"] == 12
    assert [percent for _, percent in progress] == [5, 20, 60]


def test_depth_exporter_failed_onnx_preserves_previous_artifact(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

    class FakeTensor:
        def to(self, _device):
            return self

    class FailingOnnx:
        @staticmethod
        def export(_model, _dummy_input, path: str, **_kwargs) -> None:
            Path(path).write_bytes(b"partial")
            raise RuntimeError("simulated export failure")

    class Model:
        @staticmethod
        def parameters():
            return iter(())

        @staticmethod
        def eval() -> None:
            return None

    fake_torch = types.SimpleNamespace(
        zeros=lambda *_shape: FakeTensor(),
        onnx=FailingOnnx(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    target = tmp_path / "depth.onnx"
    target.write_bytes(b"stable")

    with pytest.raises(RuntimeError, match="simulated export failure"):
        DepthModelExporter(export_dir=str(tmp_path)).export_onnx(
            Model(), model_name="depth"
        )

    assert target.read_bytes() == b"stable"
    assert not list(tmp_path.glob(".depth.staging-*.onnx"))


def test_depth_exporter_load_onnx_session_validates_file_and_provider_fallback(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

    class FakeSession:
        requested_providers: list[str] = []

        def __init__(self, path: str, providers: list[str]) -> None:
            self.path = path
            self._providers = providers
            FakeSession.requested_providers = providers

        def get_providers(self) -> list[str]:
            return self._providers

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    fake_ort.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    exporter = DepthModelExporter(export_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ONNX file not found"):
        exporter.load_onnx_session(tmp_path / "missing.onnx")

    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    session = exporter.load_onnx_session(onnx_path)

    assert session.path == str(onnx_path)
    assert FakeSession.requested_providers == ["CPUExecutionProvider"]


def test_depth_exporter_tensorrt_handles_missing_file_without_tensorrt(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

    monkeypatch.setitem(sys.modules, "tensorrt", None)
    progress: list[tuple[str, int]] = []
    exporter = DepthModelExporter(
        export_dir=str(tmp_path),
        progress_cb=lambda msg, pct: progress.append((msg, pct)),
    )

    assert exporter.export_tensorrt(tmp_path / "missing.onnx") is None
    assert progress[-1][1] == 100
    assert "ONNX file not found" in progress[-1][0]


def test_depth_exporter_tensorrt_builds_with_sanitized_workspace(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

    class FakeLogger:
        WARNING = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class FakeNetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 0

    class FakeMemoryPoolType:
        WORKSPACE = object()

    class FakeBuilderFlag:
        FP16 = object()

    class FakeParser:
        num_errors = 0

        def __init__(self, _network, _logger) -> None:
            self.network = _network
            self.logger = _logger

        def parse(self, data: bytes) -> bool:
            return data == b"onnx"

        def get_error(self, index: int) -> str:
            return f"error-{index}"

    class FakeConfig:
        def __init__(self) -> None:
            self.memory_limit = None
            self.flags: list[object] = []

        def set_memory_pool_limit(self, _pool, limit: int) -> None:
            self.memory_limit = limit

        def set_flag(self, flag: object) -> None:
            self.flags.append(flag)

    class FakeBuilder:
        last = None
        platform_has_fast_fp16 = True

        def __init__(self, _logger) -> None:
            self.config = None
            FakeBuilder.last = self

        def create_network(self, flags: int) -> object:
            self.flags = flags
            return object()

        def create_builder_config(self) -> FakeConfig:
            self.config = FakeConfig()
            return self.config

        def build_serialized_network(self, _network, _config) -> bytes:
            return b"engine"

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.Logger = FakeLogger
    fake_trt.Builder = FakeBuilder
    fake_trt.NetworkDefinitionCreationFlag = FakeNetworkDefinitionCreationFlag
    fake_trt.OnnxParser = FakeParser
    fake_trt.MemoryPoolType = FakeMemoryPoolType
    fake_trt.BuilderFlag = FakeBuilderFlag
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    onnx_path = tmp_path / "depth.onnx"
    onnx_path.write_bytes(b"onnx")
    progress: list[tuple[str, int]] = []
    exporter = DepthModelExporter(
        export_dir=str(tmp_path),
        progress_cb=lambda msg, pct: progress.append((msg, pct)),
    )

    engine_path = exporter.export_tensorrt(
        onnx_path,
        workspace_gb=float("nan"),
    )

    assert engine_path == tmp_path / "depth.engine"
    assert engine_path.read_bytes() == b"engine"
    assert FakeBuilder.last.config.memory_limit == 2 * (1 << 30)
    assert FakeBuilder.last.config.flags == [FakeBuilderFlag.FP16]
    assert [percent for _, percent in progress] == [62, 65, 85, 100]
