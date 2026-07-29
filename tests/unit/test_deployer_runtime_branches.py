from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.deployment import deployer as module


class DictConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


class Logger:
    def __init__(self):
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.error_messages: list[str] = []
        self.debug_messages: list[str] = []

    def _add(self, target, message, args):
        target.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs):
        self._add(self.info_messages, message, args)

    def warning(self, message, *args, **_kwargs):
        self._add(self.warning_messages, message, args)

    def error(self, message, *args, **_kwargs):
        self._add(self.error_messages, message, args)

    def debug(self, message, *args, **_kwargs):
        self._add(self.debug_messages, message, args)


class FakePackager:
    def __init__(self, *_args):
        self.validated = []

    def validate_package(self, path):
        self.validated.append(path)
        return {"valid": True}


class BadPathLike(os.PathLike):
    def __fspath__(self):
        raise TypeError("bad path")


def _bare_deployer(tmp_path, **config_values):
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = Logger()
    deployer.config = DictConfig(
        {
            "paths.output": str(tmp_path / "runs"),
            "optimization.target_device": "cpu",
            **config_values,
        }
    )
    deployer.config_manager = deployer.config
    deployer.onnx = False
    deployer.tensorrt = False
    deployer.openvino = False
    deployer.quantization = "int8"
    return deployer


def test_deployer_helpers_cover_pathlike_and_artifact_types(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    generic = tmp_path / "model.bin"
    generic.write_bytes(b"generic")
    directory = tmp_path / "model_dir"
    directory.mkdir()
    (directory / "weights.bin").write_bytes(b"weights")

    assert module._non_empty_str(tmp_path / "value", "fallback") == os.fspath(
        tmp_path / "value"
    )
    assert module._config_bool(None, True) is True
    assert module._config_bool(" YES ") is True
    assert module._config_bool("off", True) is False
    assert module._config_bool("ambiguous", True) is True
    assert module._positive_int(object(), 7) == 7
    assert module._valid_requested_export_artifact("custom", generic, source)
    assert module._valid_requested_export_artifact("custom", directory, source)
    assert not module._valid_requested_export_artifact("onnx", True, source)
    assert not module._valid_requested_export_artifact(
        "onnx",
        BadPathLike(),
        source,
    )
    assert not module._valid_requested_export_artifact(
        "onnx",
        tmp_path / "missing.onnx",
        source,
    )
    assert not module._valid_requested_export_artifact("onnx", generic, source)
    assert not module._valid_requested_export_artifact("custom", source, source)
    assert module._artifact_size_bytes(generic) == len(b"generic")


def test_deployer_initialization_uses_configured_auto_detect_without_detector(
    monkeypatch,
):
    config = DictConfig(
        {
            "edge.auto_detect": "yes",
            "edge.device_type": "auto",
            "deployment.optimization.onnx": True,
        }
    )
    monkeypatch.setattr(module, "DEVICE_DETECTION_AVAILABLE", False)
    monkeypatch.setattr(module, "PathHelper", lambda _config: object())
    monkeypatch.setattr(module, "DeploymentPackager", FakePackager)

    deployer = module.UnifiedEdgeDeployer(
        auto_detect=None,
        validate_config=False,
        config_manager=config,
    )

    assert deployer.auto_detect is True
    assert deployer.device_detector is None
    assert deployer.onnx is True
    assert isinstance(deployer.packager, FakePackager)


def test_auto_detection_applies_recommendations_and_runtime_overrides(
    monkeypatch,
):
    class Detector:
        def __init__(self, _logger):
            self.detect_calls = 0

        def detect(self):
            self.detect_calls += 1
            return "cpu"

        def get_recommended_config(self):
            return {
                "use_tensorrt": True,
                "fp16": True,
                "quantization": "fp16",
                "ignored": "value",
            }

    config = DictConfig(
        {
            "edge.auto_detect": True,
            "edge.device_type": "auto",
        }
    )
    monkeypatch.setattr(module, "DEVICE_DETECTION_AVAILABLE", True)
    monkeypatch.setattr(module, "DeviceDetector", Detector)
    monkeypatch.setattr(module, "PathHelper", lambda _config: object())
    monkeypatch.setattr(module, "DeploymentPackager", FakePackager)
    monkeypatch.setattr(module, "validate_deployment_environment", lambda _logger: None)

    deployer = module.UnifiedEdgeDeployer(
        auto_detect=None,
        validate_config=False,
        config_manager=config,
    )

    assert deployer.tensorrt is True
    assert deployer.fp16 is True
    assert deployer.quantization == "fp16"
    assert config.values["optimization.target_device"] == "cpu"
    assert deployer.device_detector.detect_calls == 2


def test_device_configuration_normalizes_manual_value_and_handles_detection_error(
    monkeypatch,
):
    class BrokenDetector:
        def detect(self):
            raise RuntimeError("probe failed")

    deployer = _bare_deployer(
        Path.cwd(),
        **{"edge.device_type": " X86 "},
    )
    deployer.auto_detect = True
    deployer.device_detector = BrokenDetector()
    deployer.tensorrt = True
    applied = []
    monkeypatch.setattr(
        deployer,
        "_apply_manual_device_config",
        lambda value: applied.append(value),
    )

    deployer._configure_device()

    assert applied == ["x86"]
    assert deployer._get_detected_device_type() is None
    assert any("probe failed" in message for message in deployer.logger.debug_messages)


def test_device_configuration_invokes_jetson_check_and_manual_failures_are_logged(
    monkeypatch,
):
    class JetsonDetector:
        def detect(self):
            return "jetson"

    deployer = _bare_deployer(
        Path.cwd(),
        **{"edge.device_type": "auto"},
    )
    deployer.auto_detect = False
    deployer.device_detector = JetsonDetector()
    deployer.tensorrt = True
    calls = []
    monkeypatch.setattr(
        deployer,
        "_check_jetson_tensorrt_setup",
        lambda: calls.append("jetson"),
    )
    deployer._configure_device()
    assert calls == ["jetson"]

    import yolov8.utils.device as device_module

    monkeypatch.setattr(
        device_module,
        "get_optimized_config_for_device",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("config failed")),
    )
    deployer._apply_manual_device_config("cpu")
    assert any("config failed" in item for item in deployer.logger.warning_messages)

    deployer.device_detector = None
    deployer._auto_detect_and_configure_device()


def test_jetson_setup_logs_issues_and_tolerates_checker_error(monkeypatch):
    from yolov8.utils import jetson

    deployer = _bare_deployer(Path.cwd())
    monkeypatch.setattr(
        jetson,
        "check_jetson_tensorrt_setup",
        lambda *_args: (False, ["missing runtime"]),
    )

    class Helper:
        def __init__(self, *_args):
            return None

        def get_installation_guide(self):
            return {"jetson": ["install package"]}

    monkeypatch.setattr(jetson, "JetsonTensorRTHelper", Helper)
    deployer._check_jetson_tensorrt_setup()
    assert any("missing runtime" in item for item in deployer.logger.warning_messages)
    assert any("install package" in item for item in deployer.logger.info_messages)

    monkeypatch.setattr(
        jetson,
        "check_jetson_tensorrt_setup",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("checker failed")),
    )
    deployer._check_jetson_tensorrt_setup()
    assert any("checker failed" in item for item in deployer.logger.warning_messages)


def test_export_metadata_loader_handles_invalid_and_non_object_json(tmp_path):
    deployer = _bare_deployer(tmp_path)
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    sequence = tmp_path / "sequence.json"
    sequence.write_text("[]", encoding="utf-8")
    valid = tmp_path / "valid.json"
    valid.write_text('{"schema_version": 3}', encoding="utf-8")

    assert deployer._load_export_metadata(invalid) is None
    assert deployer._load_export_metadata(sequence) is None
    assert deployer._load_export_metadata(valid) == {"schema_version": 3}


def test_deployer_config_validation_propagates_and_logs_failure(
    tmp_path,
    monkeypatch,
):
    import yolov8.utils.config_validator as validator_module

    deployer = _bare_deployer(tmp_path)
    monkeypatch.setattr(
        validator_module.ConfigValidator,
        "load_and_validate",
        lambda _self: (_ for _ in ()).throw(ValueError("invalid config")),
    )

    with pytest.raises(ValueError, match="invalid config"):
        deployer._validate_config(str(tmp_path / "config.yaml"))

    assert any("invalid config" in item for item in deployer.logger.error_messages)


def test_benchmark_runner_records_each_artifact_once_and_isolates_bad_results(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    calls = []

    class Benchmark:
        def __init__(self, *_args):
            return None

        def benchmark_model(self, path):
            calls.append(path)
            return SimpleNamespace(
                results=[
                    SimpleNamespace(
                        backend="runtime",
                        error=None,
                        infer_ms_mean=1.23456,
                        fps=99.999,
                        total_ms_mean=2.34567,
                    ),
                    SimpleNamespace(backend="failed", error="failed"),
                    SimpleNamespace(
                        backend="malformed",
                        error=None,
                        infer_ms_mean="bad",
                        fps=1,
                        total_ms_mean=1,
                    ),
                ]
            )

        def compare_models(self, *_args):
            raise RuntimeError("comparison failed")

    import yolov8.optimization.benchmark as benchmark_module

    monkeypatch.setattr(benchmark_module, "PerformanceBenchmark", Benchmark)
    deployer = _bare_deployer(tmp_path)

    results = deployer._benchmark_export_artifacts(
        str(source),
        {"onnx": str(onnx)},
    )

    assert calls == [str(source), str(onnx)]
    assert results == {
        "runtime": {
            "latency_ms": 1.235,
            "fps": 100.0,
            "total_ms": 2.346,
        },
        "source:runtime": {
            "latency_ms": 1.235,
            "fps": 100.0,
            "total_ms": 2.346,
        },
        "onnx:runtime": {
            "latency_ms": 1.235,
            "fps": 100.0,
            "total_ms": 2.346,
        },
    }
    assert any("malformed" in item for item in deployer.logger.warning_messages)
    assert any("comparison failed" in item for item in deployer.logger.debug_messages)


def test_benchmark_runner_handles_initialization_and_artifact_failures(
    tmp_path,
    monkeypatch,
):
    import yolov8.optimization.benchmark as benchmark_module

    deployer = _bare_deployer(tmp_path)
    monkeypatch.setattr(
        benchmark_module,
        "PerformanceBenchmark",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("init failed")),
    )
    assert deployer._benchmark_export_artifacts("model.pt", {}) == {}

    class FailingBenchmark:
        def __init__(self, *_args):
            return None

        def benchmark_model(self, path):
            raise RuntimeError(f"failed {path}")

        def compare_models(self, *_args):
            return None

    monkeypatch.setattr(
        benchmark_module,
        "PerformanceBenchmark",
        FailingBenchmark,
    )
    assert deployer._benchmark_export_artifacts(
        "model.pt",
        {"onnx": "model.onnx"},
    ) == {}
    assert any("Benchmark failed" in item for item in deployer.logger.warning_messages)


def test_optimize_model_without_export_returns_validated_source(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    deployer = _bare_deployer(tmp_path)

    result = deployer.optimize_model(str(source))

    assert result == str(source)
    assert deployer.last_export_artifacts == {}


def test_optimize_model_uses_default_weight_path_and_rejects_missing_file(tmp_path):
    output_dir = tmp_path / "training"
    weights = output_dir / "weights"
    weights.mkdir(parents=True)
    source = weights / "best.pt"
    source.write_bytes(b"source")
    deployer = _bare_deployer(
        tmp_path,
        **{"model.output_dir": str(output_dir)},
    )

    assert deployer.optimize_model() == str(source)

    source.unlink()
    with pytest.raises(FileNotFoundError, match="模型文件不存在"):
        deployer.optimize_model()


def test_fresh_export_runs_benchmark_once_and_persists_summary(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    exported = tmp_path / "model.onnx"

    class Optimizer:
        def __init__(self, *_args, **_kwargs):
            return None

        def export(self, format):
            assert format == "onnx"
            exported.write_bytes(b"onnx")
            return str(exported)

    monkeypatch.setattr(module, "ModelOptimizer", Optimizer)
    deployer = _bare_deployer(tmp_path)
    deployer.onnx = True
    calls = []
    monkeypatch.setattr(
        deployer,
        "_benchmark_export_artifacts",
        lambda source_path, artifacts: (
            calls.append((source_path, artifacts.copy()))
            or {"source:pytorch": {"fps": 10.0}}
        ),
    )

    result = deployer.optimize_model(str(source), run_benchmark=True)

    assert result == str(exported)
    assert calls == [(str(source), {"onnx": str(exported)})]
    metadata_files = list(
        (tmp_path / "runs" / "detect" / "export").glob("*.meta.json")
    )
    assert len(metadata_files) == 1
    payload = json.loads(metadata_files[0].read_text(encoding="utf-8"))
    assert payload["benchmark"]["source:pytorch"]["fps"] == 10.0


def test_package_delegation_and_empty_packager_result(tmp_path):
    deployer = _bare_deployer(tmp_path)
    deployer.packager = FakePackager()
    assert deployer.validate_deployment_package("package") == {"valid": True}

    deployer.optimize_model = lambda *_args, **_kwargs: "model.onnx"
    deployer.package_name = "package"
    deployer.include_dependencies = True
    deployer.compress = False
    deployer.packager.create_package = lambda **_kwargs: ""
    with pytest.raises(RuntimeError, match="empty path"):
        deployer.create_deployment_package("model.pt")


def test_save_export_metadata_includes_benchmark_and_survives_trt_fingerprint_error(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    metadata = tmp_path / "export.json"
    deployer = _bare_deployer(tmp_path)
    monkeypatch.setattr(
        module,
        "build_tensorrt_runtime_fingerprint",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("runtime unavailable")),
    )

    deployer._save_export_meta(
        metadata,
        str(source),
        deployer._get_model_hash(str(source)),
        ["tensorrt"],
        str(engine),
        {"tensorrt": str(engine)},
        {"source:runtime": {"fps": 1.0}},
    )

    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert payload["benchmark"]["source:runtime"]["fps"] == 1.0
    assert "runtime_fingerprints" not in payload
    assert any("runtime unavailable" in item for item in deployer.logger.warning_messages)
