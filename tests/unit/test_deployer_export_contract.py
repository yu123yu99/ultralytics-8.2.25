import hashlib
import subprocess
import sys
from pathlib import Path

import pytest


class DictConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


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
        model_filename = "model"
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
    model_filename = "model" if model_ext == "dir" else f"model{model_ext}"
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
        "model",
        "dir",
    )

    source = (package_path / "scripts" / "run_deployment.py").read_text(encoding="utf-8")
    assert "import openvino" in source
    assert "OpenVINO Runtime version" in source
