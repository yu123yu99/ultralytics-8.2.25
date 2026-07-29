import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class DictConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


class TestLogger:
    def __init__(self):
        self.info_messages = []
        self.warning_messages = []
        self.error_messages = []
        self.debug_messages = []

    def info(self, message, *args, **_kwargs):
        self.info_messages.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs):
        self.warning_messages.append(str(message) % args if args else str(message))

    def error(self, message, *args, **_kwargs):
        self.error_messages.append(str(message) % args if args else str(message))

    def debug(self, message, *args, **_kwargs):
        self.debug_messages.append(str(message) % args if args else str(message))


def test_deployer_numeric_config_parsers_reject_ambiguous_values():
    from yolov8.deployment.deployer import _config_bool, _positive_int

    assert _config_bool(1) is True
    assert _config_bool(0) is False
    assert _config_bool(float("nan"), default=False) is False
    assert _config_bool(2, default=True) is True
    assert _positive_int(True, 7) == 7


def test_packager_preserves_openvino_runtime_directory_suffix(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    source_dir = tmp_path / "yolov8n_openvino_model"
    source_dir.mkdir()
    (source_dir / "yolov8n.xml").write_text("<net />\n", encoding="utf-8")
    destination = tmp_path / "models"
    destination.mkdir()
    packager = DeploymentPackager(DictConfig(), TestLogger())

    model_filename, model_ext = packager._copy_model(source_dir, destination)

    assert model_filename == "model_openvino_model"
    assert model_ext == "dir"
    assert (destination / model_filename / "yolov8n.xml").is_file()


def test_packager_detects_renamed_openvino_directory_from_ir_file(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    source_dir = tmp_path / "renamed_backend"
    source_dir.mkdir()
    (source_dir / "network.xml").write_text("<net />\n", encoding="utf-8")
    destination = tmp_path / "models"
    destination.mkdir()
    packager = DeploymentPackager(DictConfig(), TestLogger())

    model_filename, model_ext = packager._copy_model(source_dir, destination)

    assert model_filename == "model_openvino_model"
    assert model_ext == "dir"


def test_packager_keeps_unknown_directory_backend_generic(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    source_dir = tmp_path / "custom_backend"
    source_dir.mkdir()
    (source_dir / "weights.bin").write_bytes(b"weights")
    destination = tmp_path / "models"
    destination.mkdir()
    packager = DeploymentPackager(DictConfig(), TestLogger())

    model_filename, model_ext = packager._copy_model(source_dir, destination)

    assert model_filename == "model"
    assert model_ext == "dir"
    assert packager._backend_runtime_spec(model_ext, model_filename) is None


def _build_deployer(module, tmp_path, *, onnx=True, tensorrt=False, openvino=False):
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = TestLogger()
    deployer.config = DictConfig(
        {
            "paths.output": str(tmp_path / "runs"),
            "optimization.target_device": "cpu",
        }
    )
    deployer.config_manager = deployer.config
    deployer.onnx = onnx
    deployer.tensorrt = tensorrt
    deployer.openvino = openvino
    deployer.quantization = "int8"
    return deployer


def _expected_meta_path(model_path: Path, export_root: Path) -> Path:
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    return export_root / f"{model_path.name}.{model_hash[:8]}.meta.json"


def _cache_metadata(
    source: Path,
    artifacts: dict[str, Path],
    formats: list[str],
    *,
    config=None,
    runtime_fingerprints=None,
):
    from yolov8.deployment.export_cache import (
        EXPORT_CACHE_SCHEMA_VERSION,
        build_artifact_integrity,
        build_export_request_snapshot,
        export_request_digest,
    )

    export_request = build_export_request_snapshot(config or DictConfig(), formats)
    payload = {
        "schema_version": EXPORT_CACHE_SCHEMA_VERSION,
        "model_hash": hashlib.sha256(source.read_bytes()).hexdigest(),
        "formats": formats,
        "optimized_model": str(next(iter(artifacts.values()))),
        "artifacts": {name: str(path) for name, path in artifacts.items()},
        "artifact_integrity": {
            name: build_artifact_integrity(path)
            for name, path in artifacts.items()
        },
        "export_request": export_request,
        "export_request_sha256": export_request_digest(export_request),
    }
    if runtime_fingerprints is not None:
        payload["runtime_fingerprints"] = runtime_fingerprints
    return payload


def test_deployer_fails_when_all_requested_exports_fail(monkeypatch, tmp_path):
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    export_root = tmp_path / "runs" / "detect" / "export"

    class FailingOptimizer:
        def __init__(self, *_args, **_kwargs):
            return None

        def export(self, format):
            raise RuntimeError(f"{format} failed")

    monkeypatch.setattr(module, "ModelOptimizer", FailingOptimizer)
    deployer = _build_deployer(module, tmp_path, onnx=True)

    with pytest.raises(RuntimeError, match="No requested deployment export produced"):
        deployer.optimize_model(str(model_path), run_benchmark=False)

    assert not _expected_meta_path(model_path, export_root).exists()


def test_deployer_rejects_export_result_that_reuses_source_model(monkeypatch, tmp_path):
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")

    class SourcePathOptimizer:
        def __init__(self, *_args, **_kwargs):
            return None

        def export(self, format):
            assert format == "onnx"
            return str(model_path)

    monkeypatch.setattr(module, "ModelOptimizer", SourcePathOptimizer)
    deployer = _build_deployer(module, tmp_path, onnx=True)

    with pytest.raises(RuntimeError, match="No requested deployment export produced"):
        deployer.optimize_model(str(model_path), run_benchmark=False)


def test_manual_device_configuration_does_not_require_detector(monkeypatch):
    from yolov8.deployment import deployer as module
    from yolov8.utils import device as device_module

    manager = object.__new__(module.UnifiedEdgeDeployer)
    manager.logger = TestLogger()
    manager.device_detector = None
    manager.config_manager = DictConfig()
    manager.config = manager.config_manager
    manager.quantization = "int8"
    manager.fp16 = False
    manager.tensorrt = False
    manager.openvino = False
    manager.onnx = True
    monkeypatch.setattr(
        device_module,
        "get_optimized_config_for_device",
        lambda **_kwargs: {
            "quantization": "fp16",
            "fp16": True,
            "export_formats": ["openvino"],
        },
    )

    manager._apply_manual_device_config("x86")

    assert manager.quantization == "fp16"
    assert manager.fp16 is True
    assert manager.openvino is True
    assert manager.tensorrt is False
    assert manager.onnx is False
    assert manager.config_manager.values["optimization.target_device"] == "x86"


def test_deployer_rejects_non_boolean_auto_detect(monkeypatch):
    from yolov8.deployment import deployer as module

    config = DictConfig()
    monkeypatch.setattr(module, "DEVICE_DETECTION_AVAILABLE", False)
    monkeypatch.setattr(module, "PathHelper", lambda _config: object())

    with pytest.raises(TypeError, match="auto_detect"):
        module.UnifiedEdgeDeployer(
            auto_detect="false",
            validate_config=False,
            config_manager=config,
        )


def test_deployer_invalidates_incompatible_tensorrt_cache_and_reexports(
    monkeypatch, tmp_path
):
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    export_root = tmp_path / "runs" / "detect" / "export"
    export_root.mkdir(parents=True)
    stale_engine = tmp_path / "stale.engine"
    stale_engine.write_bytes(b"stale-engine")
    fresh_engine = tmp_path / "fresh.engine"
    meta_path = _expected_meta_path(model_path, export_root)
    meta_path.write_text(
        json.dumps(
            _cache_metadata(
                model_path,
                {"tensorrt": stale_engine},
                ["tensorrt"],
                runtime_fingerprints={
                    "tensorrt": {"tensorrt_version": "old"}
                },
            )
        ),
        encoding="utf-8",
    )
    export_calls = []

    class FakeOptimizer:
        def __init__(self, *_args, **_kwargs):
            return None

        def export(self, format):
            export_calls.append(format)
            fresh_engine.write_bytes(b"fresh-engine")
            return str(fresh_engine)

    fingerprint = SimpleNamespace(
        to_dict=lambda: {"tensorrt_version": "10.13.0"}
    )
    monkeypatch.setattr(module, "ModelOptimizer", FakeOptimizer)
    monkeypatch.setattr(
        module,
        "evaluate_cached_tensorrt_engine",
        lambda *_args: SimpleNamespace(
            reusable=False,
            reason="runtime fingerprint changed",
        ),
    )
    monkeypatch.setattr(
        module,
        "build_tensorrt_runtime_fingerprint",
        lambda *_args: fingerprint,
    )
    deployer = _build_deployer(module, tmp_path, onnx=False, tensorrt=True)

    result = deployer.optimize_model(str(model_path), run_benchmark=False)

    assert result == str(fresh_engine)
    assert deployer.last_export_artifacts == {
        "tensorrt": str(fresh_engine)
    }
    assert export_calls == ["tensorrt"]
    assert any(
        "Invalidating cached TensorRT engine" in message
        for message in deployer.logger.warning_messages
    )
    updated_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert updated_meta["schema_version"] == 3
    assert updated_meta["artifacts"]["tensorrt"] == str(fresh_engine)
    assert updated_meta["runtime_fingerprints"]["tensorrt"] == {
        "tensorrt_version": "10.13.0"
    }


def test_deployer_reuses_compatible_validated_tensorrt_cache(monkeypatch, tmp_path):
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    export_root = tmp_path / "runs" / "detect" / "export"
    export_root.mkdir(parents=True)
    cached_engine = tmp_path / "cached.engine"
    cached_engine.write_bytes(b"cached-engine")
    _expected_meta_path(model_path, export_root).write_text(
        json.dumps(
            _cache_metadata(
                model_path,
                {"tensorrt": cached_engine},
                ["tensorrt"],
                runtime_fingerprints={
                    "tensorrt": {"tensorrt_version": "10.13.0"}
                },
            )
        ),
        encoding="utf-8",
    )

    class UnexpectedOptimizer:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("compatible cache must bypass exporter")

    monkeypatch.setattr(module, "ModelOptimizer", UnexpectedOptimizer)
    monkeypatch.setattr(
        module,
        "evaluate_cached_tensorrt_engine",
        lambda *_args: SimpleNamespace(reusable=True, reason="validated"),
    )
    deployer = _build_deployer(module, tmp_path, onnx=False, tensorrt=True)

    result = deployer.optimize_model(str(model_path), run_benchmark=False)

    assert result == str(cached_engine)
    assert deployer.last_export_artifacts == {
        "tensorrt": str(cached_engine)
    }
    assert any(
        "兼容且可加载" in message for message in deployer.logger.info_messages
    )


def test_cached_export_still_runs_requested_benchmark(monkeypatch, tmp_path):
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    cached_onnx = tmp_path / "cached.onnx"
    cached_onnx.write_bytes(b"onnx")
    export_root = tmp_path / "runs" / "detect" / "export"
    export_root.mkdir(parents=True)
    deployer = _build_deployer(module, tmp_path, onnx=True)
    meta_path = _expected_meta_path(model_path, export_root)
    meta_path.write_text(
        json.dumps(
            _cache_metadata(
                model_path,
                {"onnx": cached_onnx},
                ["onnx"],
                config=deployer.config,
            )
        ),
        encoding="utf-8",
    )
    benchmark_calls = []
    monkeypatch.setattr(
        deployer,
        "_benchmark_export_artifacts",
        lambda source, artifacts: (
            benchmark_calls.append((source, artifacts.copy()))
            or {"source:pytorch": {"fps": 10.0}}
        ),
    )

    class UnexpectedOptimizer:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("cache reuse must not export again")

    monkeypatch.setattr(module, "ModelOptimizer", UnexpectedOptimizer)

    result = deployer.optimize_model(str(model_path), run_benchmark=True)

    assert result == str(cached_onnx)
    assert benchmark_calls == [
        (str(model_path), {"onnx": str(cached_onnx)})
    ]
    updated = json.loads(meta_path.read_text(encoding="utf-8"))
    assert updated["benchmark"]["source:pytorch"]["fps"] == 10.0


def test_deploy_reports_failed_when_package_path_is_missing(tmp_path):
    from yolov8.deployment import deployer as module

    missing_package = tmp_path / "missing_package"
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = TestLogger()
    deployer.create_deployment_package = lambda model_path=None: str(missing_package)

    result = deployer.deploy(str(tmp_path / "model.pt"))

    assert result["status"] == "failed"
    assert result["artifact_path"] == ""
    assert result["size_mb"] == 0.0
    assert result["error"]


def test_deploy_passes_run_benchmark_to_package_creation(tmp_path):
    from yolov8.deployment import deployer as module

    package_path = tmp_path / "package"
    package_path.mkdir()
    calls = []
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = TestLogger()

    def _create_package(model_path=None, run_benchmark=False):
        calls.append((model_path, run_benchmark))
        return str(package_path)

    deployer.create_deployment_package = _create_package

    result = deployer.deploy(str(tmp_path / "model.pt"), run_benchmark=True)

    assert result["status"] == "success"
    assert calls == [(str(tmp_path / "model.pt"), True)]


def _build_generated_package(module, tmp_path, model_ext):
    package_path = tmp_path / "package"
    models_dir = package_path / "models"
    scripts_dir = package_path / "scripts"
    configs_dir = package_path / "configs"
    for directory in (models_dir, scripts_dir, configs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if model_ext == "dir":
        model_filename = "model_openvino_model"
        model_path = models_dir / model_filename
        model_path.mkdir()
        (model_path / "model.xml").write_text("<net />\n", encoding="utf-8")
    else:
        model_filename = {
            ".onnx": "model.onnx",
            ".engine": "model.engine",
        }[model_ext]
        (models_dir / model_filename).write_bytes(b"model")

    (configs_dir / "config.yaml").write_text(
        "deployment:\n  verify_runner_timeout_sec: 5\n",
        encoding="utf-8",
    )
    (scripts_dir / "run_deployment.py").write_text(
        "print('runner marker')\n",
        encoding="utf-8",
    )

    packager = module.DeploymentPackager(
        DictConfig({"deployment.verify_runner_timeout_sec": 5}),
        TestLogger(),
    )
    packager._create_verification_script(
        str(scripts_dir),
        model_filename,
        model_ext,
    )
    return packager, package_path


@pytest.mark.parametrize(
    ("model_ext", "module_name", "runtime_name", "install_command"),
    [
        (".onnx", "onnxruntime", "ONNX Runtime", "pip install onnxruntime"),
        ("dir", "openvino", "OpenVINO Runtime", "pip install openvino"),
        (".engine", "tensorrt", "TensorRT Runtime", "pip install tensorrt"),
    ],
)
def test_generated_verifier_reports_missing_selected_backend_runtime(
    tmp_path,
    model_ext,
    module_name,
    runtime_name,
    install_command,
):
    from yolov8.deployment import packaging_utils as module

    _packager, package_path = _build_generated_package(module, tmp_path, model_ext)
    (package_path / "scripts" / f"{module_name}.py").write_text(
        f"raise ImportError('simulated missing {module_name}')\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(package_path / "scripts" / "verify_deployment.py")],
        cwd=str(package_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    output = result.stdout or ""

    assert result.returncode != 0, output
    assert f"[ERROR] {runtime_name} NOT FOUND" in output
    assert install_command in output
    assert "runner marker" not in output
    assert "Traceback" not in output


@pytest.mark.parametrize("model_ext", [".onnx", "dir", ".engine"])
def test_generated_python_deployment_scripts_are_ascii_safe(tmp_path, model_ext):
    from yolov8.deployment import packaging_utils as module

    packager, package_path = _build_generated_package(module, tmp_path, model_ext)
    model_filename = (
        "model_openvino_model" if model_ext == "dir" else f"model{model_ext}"
    )
    packager._create_deployment_script(
        str(package_path / "scripts"),
        model_filename,
        model_ext,
    )

    for script_name in ("run_deployment.py", "verify_deployment.py"):
        source = (package_path / "scripts" / script_name).read_text(encoding="utf-8")
        source.encode("ascii")


def test_generated_openvino_runner_checks_openvino_runtime(tmp_path):
    from yolov8.deployment import packaging_utils as module

    packager, package_path = _build_generated_package(module, tmp_path, "dir")
    packager._create_deployment_script(
        str(package_path / "scripts"),
        "model_openvino_model",
        "dir",
    )

    source = (package_path / "scripts" / "run_deployment.py").read_text(encoding="utf-8")
    assert "import openvino" in source
    assert "OpenVINO Runtime version" in source


def test_generated_runner_executes_streaming_inference_with_cli_overrides(tmp_path):
    from yolov8.deployment import packaging_utils as module

    package_path = tmp_path / "package"
    models_dir = package_path / "models"
    scripts_dir = package_path / "scripts"
    configs_dir = package_path / "configs"
    for directory in (models_dir, scripts_dir, configs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (models_dir / "model.pt").write_bytes(b"model")
    (configs_dir / "config.yaml").write_text(
        """deployment:
  inference:
    source: ''
    conf: 0.25
    iou: 0.45
    imgsz: 320
    device: cpu
    save: true
    show: false
    project: runs/deployment
    run_name: predict
    max_frames: 0
""",
        encoding="utf-8",
    )
    (package_path / "torch.py").write_text("__version__ = 'test'\n", encoding="utf-8")
    (package_path / "ultralytics.py").write_text(
        """import json
from pathlib import Path

class YOLO:
    def __init__(self, model_path):
        self.model_path = model_path

    def predict(self, **kwargs):
        Path(__file__).with_name('captured.json').write_text(
            json.dumps({'model_path': self.model_path, 'kwargs': kwargs}),
            encoding='utf-8',
        )
        yield object()
        yield object()
""",
        encoding="utf-8",
    )
    packager = module.DeploymentPackager(DictConfig(), TestLogger())
    packager._create_deployment_script(str(scripts_dir), "model.pt", ".pt")

    result = subprocess.run(
        [
            sys.executable,
            str(scripts_dir / "run_deployment.py"),
            "0",
            "--conf",
            "0.7",
            "--max-frames",
            "1",
            "--no-save",
        ],
        cwd=str(package_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout
    assert "Processed 1 frame(s)" in result.stdout
    captured = json.loads((package_path / "captured.json").read_text(encoding="utf-8"))
    assert captured["model_path"] == str(models_dir / "model.pt")
    assert captured["kwargs"] == {
        "source": 0,
        "conf": 0.7,
        "iou": 0.45,
        "imgsz": 320,
        "device": "cpu",
        "save": False,
        "show": False,
        "project": "runs/deployment",
        "name": "predict",
        "stream": True,
    }
    generated_source = (scripts_dir / "run_deployment.py").read_text(encoding="utf-8")
    assert "Inference loop placeholder" not in generated_source


def test_packager_writes_resolved_inference_config_and_backend_requirement(monkeypatch, tmp_path):
    import yaml

    from yolov8.deployment import packaging_utils as module

    monkeypatch.chdir(tmp_path)
    values = {
        "deployment.inference.source": "camera.mp4",
        "deployment.inference.conf": 0.6,
        "deployment.inference.iou": 0.4,
        "deployment.inference.imgsz": 416,
        "deployment.inference.device": "cpu",
        "deployment.inference.save": False,
        "deployment.inference.show": False,
        "deployment.inference.project": "runs/edge",
        "deployment.inference.run_name": "inspection",
        "deployment.inference.max_frames": 12,
        "deployment.runtime_requirements.onnx": "onnxruntime==1.20.0",
        "project_health.expected_ultralytics_version": "8.4.19",
    }
    packager = module.DeploymentPackager(DictConfig(values), TestLogger())
    config_dir = tmp_path / "configs"
    package_dir = tmp_path / "package"
    config_dir.mkdir()
    package_dir.mkdir()

    packager._copy_config(str(config_dir))
    packager._write_dependencies(
        str(package_dir),
        model_ext=".onnx",
        model_filename="model.onnx",
    )

    payload = yaml.safe_load((config_dir / "config.yaml").read_text(encoding="utf-8"))
    assert payload["deployment"]["inference"] == {
        "source": "camera.mp4",
        "conf": 0.6,
        "iou": 0.4,
        "imgsz": 416,
        "device": "cpu",
        "save": False,
        "show": False,
        "project": "runs/edge",
        "run_name": "inspection",
        "max_frames": 12,
    }
    requirements = (package_dir / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "ultralytics==8.4.19" in requirements
    assert "onnxruntime==1.20.0" in requirements


def test_package_rebuild_replaces_stale_backend_artifacts(monkeypatch, tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    package_root = tmp_path / "packages"
    onnx_model = tmp_path / "first.onnx"
    torch_model = tmp_path / "second.pt"
    onnx_model.write_bytes(b"onnx")
    torch_model.write_bytes(b"torch")
    packager = DeploymentPackager(
        DictConfig({"deployment.package_dir": str(package_root)}),
        TestLogger(),
    )

    package_path = Path(
        packager.create_package(
            onnx_model,
            package_name="replaceable",
            include_dependencies=False,
        )
    )
    assert (package_path / "models" / "model.onnx").is_file()

    rebuilt_path = Path(
        packager.create_package(
            torch_model,
            package_name="replaceable",
            include_dependencies=False,
        )
    )

    assert rebuilt_path == package_path
    assert not (rebuilt_path / "models" / "model.onnx").exists()
    assert (rebuilt_path / "models" / "model.pt").read_bytes() == b"torch"


def test_package_build_failure_preserves_previous_delivery(
    monkeypatch, tmp_path
):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    package_root = tmp_path / "packages"
    first_model = tmp_path / "first.pt"
    replacement_model = tmp_path / "replacement.pt"
    first_model.write_bytes(b"stable")
    replacement_model.write_bytes(b"replacement")
    packager = DeploymentPackager(
        DictConfig({"deployment.package_dir": str(package_root)}),
        TestLogger(),
    )
    package_path = Path(
        packager.create_package(
            first_model,
            package_name="stable",
            include_dependencies=False,
        )
    )

    monkeypatch.setattr(
        packager,
        "_create_verification_script",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("injected failure")),
    )
    with pytest.raises(RuntimeError, match="injected failure"):
        packager.create_package(
            replacement_model,
            package_name="stable",
            include_dependencies=False,
        )

    assert (package_path / "models" / "model.pt").read_bytes() == b"stable"
    assert not list(package_root.glob(".stable.staging-*"))
    assert not list(package_root.glob(".stable.backup-*"))


def test_package_transaction_retries_transient_windows_permission_error(
    monkeypatch, tmp_path
):
    from yolov8.deployment.package_transaction import (
        DeploymentPackageTransaction,
        PackageTransactionSettings,
    )

    target = tmp_path / "package"
    transaction = DeploymentPackageTransaction(
        target,
        PackageTransactionSettings(
            filesystem_retry_attempts=2,
            filesystem_retry_delay_seconds=0,
        ),
    )
    (transaction.staging_path / "marker.txt").write_text(
        "ready", encoding="utf-8"
    )
    original_replace = Path.replace
    replace_attempts = 0

    def _transient_replace(path, destination):
        nonlocal replace_attempts
        if path == transaction.staging_path:
            replace_attempts += 1
            if replace_attempts == 1:
                raise PermissionError("simulated scanner lock")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", _transient_replace)

    with transaction:
        transaction.commit(lambda path: path.stat())

    assert replace_attempts == 2
    assert (target / "marker.txt").read_text(encoding="utf-8") == "ready"


def test_requested_export_validation_accepts_adapter_torchscript_and_rejects_empty_artifacts(
    tmp_path,
):
    from yolov8.deployment.deployer import _valid_requested_export_artifact

    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    torchscript = tmp_path / "model.torchscript.pt"
    torchscript.write_bytes(b"torchscript")
    empty_onnx = tmp_path / "empty.onnx"
    empty_onnx.touch()
    openvino = tmp_path / "model_openvino_model"
    openvino.mkdir()

    assert _valid_requested_export_artifact("torchscript", torchscript, source)
    assert not _valid_requested_export_artifact("onnx", empty_onnx, source)
    assert not _valid_requested_export_artifact("openvino", openvino, source)
    (openvino / "model.xml").write_text("<net />", encoding="utf-8")
    assert _valid_requested_export_artifact("openvino", openvino, source)


def test_deploy_reports_recursive_directory_size(tmp_path):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    package = tmp_path / "package"
    nested = package / "nested"
    nested.mkdir(parents=True)
    (package / "first.bin").write_bytes(b"a" * (1024 * 1024))
    (nested / "second.bin").write_bytes(b"b" * (1024 * 1024))
    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.logger = TestLogger()
    deployer.create_deployment_package = lambda *_args, **_kwargs: str(package)

    result = deployer.deploy("model.pt")

    assert result["status"] == "success"
    assert result["size_mb"] == 2.0


def test_cached_multi_format_deployment_prefers_runtime_specific_artifact(tmp_path):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    openvino = tmp_path / "model_openvino_model"
    openvino.mkdir()
    (openvino / "model.xml").write_text("<net />", encoding="utf-8")
    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.logger = TestLogger()

    selected = deployer._resolve_cached_export(
        _cache_metadata(
            source,
            {"onnx": onnx, "openvino": openvino},
            ["onnx", "openvino"],
        ),
        ["onnx", "openvino"],
        str(source),
    )

    assert selected == str(openvino)
    assert deployer.last_export_artifacts == {
        "onnx": str(onnx),
        "openvino": str(openvino),
    }
