import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    os.environ.get("YOLO_RUN_REAL_EXPORT_SMOKE") != "1",
    reason="set YOLO_RUN_REAL_EXPORT_SMOKE=1 to run real model export/deploy smoke",
)


def _local_smoke_model(project_root: Path) -> Path:
    for candidate in (
        project_root / "yolov8" / "yolov8n.pt",
        project_root / "yolov8" / "ptfiles" / "yolov8n.pt",
        project_root / "yolov8" / "weights" / "yolov8n.pt",
    ):
        if candidate.exists():
            return candidate
    pytest.skip("local yolov8n.pt smoke model is not available")


def _copy_smoke_model(project_root: Path, work: Path) -> Path:
    source_model = _local_smoke_model(project_root)
    model_path = work / "yolov8n.pt"
    shutil.copy2(source_model, model_path)
    return model_path


def _require_optional_smoke(flag: str, backend_name: str) -> None:
    if os.environ.get(flag) != "1":
        pytest.skip(f"set {flag}=1 to run real {backend_name} export smoke")


def _require_tensorrt_runtime() -> None:
    try:
        import tensorrt as trt
    except ImportError:
        pytest.skip("TensorRT runtime is not available")

    try:
        major = int(str(trt.__version__).split(".", maxsplit=1)[0])
    except (TypeError, ValueError):
        return
    if major < 8 or major >= 11:
        pytest.skip(f"TensorRT {trt.__version__} is outside the supported export range")


def _write_deploy_smoke_config(project_root: Path, tmp_path: Path, export_format: str = "onnx") -> Path:
    config_data = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8")) or {}
    config_data.setdefault("paths", {})["output"] = str(tmp_path / "runs")
    deployment = config_data.setdefault("deployment", {})
    deployment["package_dir"] = str(tmp_path / "deploy_packages")
    deployment["package_name"] = f"real_{export_format}_smoke_package"
    deployment["include_dependencies"] = False
    deployment["compress"] = False
    deployment["validate_after_deploy"] = True
    deployment["verify_process_timeout_sec"] = 120
    deployment["verify_runner_timeout_sec"] = 30
    optimization = deployment.setdefault("optimization", {})
    optimization["onnx"] = export_format == "onnx"
    optimization["tensorrt"] = export_format in {"engine", "tensorrt"}
    optimization["openvino"] = export_format == "openvino"
    optimization["fp16"] = False
    runtime_optimization = config_data.setdefault("optimization", {})
    runtime_optimization["auto_detect_device"] = False
    if export_format in {"engine", "tensorrt"}:
        runtime_optimization["imgsz"] = 32

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def _create_real_deployment_package(project_root: Path, work: Path, export_format: str = "onnx"):
    model_path = _copy_smoke_model(project_root, work)
    config_path = _write_deploy_smoke_config(project_root, work, export_format=export_format)

    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    deployer = UnifiedEdgeDeployer(str(config_path), auto_detect=False, validate_config=False)
    package_path = Path(
        deployer.create_deployment_package(
            str(model_path),
            run_benchmark=False,
        )
    )
    return deployer, package_path


def _offline_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "NO_ALBUMENTATIONS_UPDATE": "1",
            "ULTRALYTICS_OFFLINE": "1",
            "WANDB_DISABLED": "true",
            "YOLO_OFFLINE": "1",
        }
    )
    return env


def _run_package_script(
    package_path: Path,
    script_name: str,
    timeout: int = 120,
    env_overrides: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    env = _offline_subprocess_env()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, str(package_path / "scripts" / script_name)],
        cwd=str(package_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _assert_exported_model_runs_inference(
    model_path: Path,
    project_root: Path,
    *,
    imgsz: int,
    device,
) -> None:
    image_path = project_root / "data" / "samples" / "bus.jpg"
    if not image_path.is_file():
        pytest.skip("local inference smoke image is not available")

    inference_code = """
import sys
from ultralytics import YOLO

model_path, image_path, imgsz_text, device_text = sys.argv[1:]
device = int(device_text) if device_text.isdigit() else device_text
results = YOLO(model_path, task="detect").predict(
    source=image_path,
    imgsz=int(imgsz_text),
    conf=0.05,
    rect=False,
    device=device,
    verbose=False,
)
if len(results) != 1 or results[0].boxes is None:
    raise SystemExit("inference did not return one detection result")
print("BACKEND_INFERENCE_OK")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            inference_code,
            str(model_path),
            str(image_path),
            str(imgsz),
            str(device),
        ],
        cwd=str(project_root),
        env=_offline_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    output = result.stdout or ""
    assert result.returncode == 0, output
    assert "BACKEND_INFERENCE_OK" in output


def test_unified_deployer_exports_real_onnx_and_packages_artifact():
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_deploy_smoke_") as work_dir:
        work = Path(work_dir)
        deployer, package_path = _create_real_deployment_package(project_root, work)

        packaged_model = package_path / "models" / "model.onnx"
        validation = deployer.validate_deployment_package(str(package_path))

        assert package_path.is_dir()
        assert packaged_model.is_file()
        assert packaged_model.stat().st_size > 0
        assert (package_path / "configs" / "config.yaml").is_file()
        assert (package_path / "scripts" / "run_deployment.py").is_file()
        assert validation["valid"], validation


def test_exported_onnx_is_valid_and_matches_pytorch_inference():
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    project_root = Path(__file__).resolve().parents[2]
    image_path = project_root / "data" / "samples" / "bus.jpg"
    if not image_path.is_file():
        pytest.skip("local inference parity image is not available")

    with tempfile.TemporaryDirectory(prefix="yolo_real_onnx_parity_") as work_dir:
        work = Path(work_dir)
        _deployer, package_path = _create_real_deployment_package(project_root, work)
        pytorch_model_path = work / "yolov8n.pt"
        onnx_model_path = package_path / "models" / "model.onnx"

        onnx_model = onnx.load(str(onnx_model_path))
        onnx.checker.check_model(onnx_model, full_check=True)

        session = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
        input_meta = session.get_inputs()[0]
        input_shape = [int(dimension) for dimension in input_meta.shape]
        runtime_outputs = session.run(
            None,
            {input_meta.name: np.zeros(input_shape, dtype=np.float32)},
        )
        assert runtime_outputs
        assert all(np.isfinite(output).all() for output in runtime_outputs)

        from ultralytics import YOLO

        predict_args = {
            "source": str(image_path),
            "imgsz": (640, 640),
            "conf": 0.05,
            "iou": 0.7,
            "rect": False,
            "device": "cpu",
            "verbose": False,
        }
        pytorch_result = YOLO(str(pytorch_model_path)).predict(**predict_args)[0]
        onnx_result = YOLO(str(onnx_model_path), task="detect").predict(**predict_args)[0]

        assert pytorch_result.boxes is not None
        assert onnx_result.boxes is not None
        np.testing.assert_array_equal(
            pytorch_result.boxes.cls.cpu().numpy(),
            onnx_result.boxes.cls.cpu().numpy(),
        )
        np.testing.assert_allclose(
            pytorch_result.boxes.conf.cpu().numpy(),
            onnx_result.boxes.conf.cpu().numpy(),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            pytorch_result.boxes.xyxy.cpu().numpy(),
            onnx_result.boxes.xyxy.cpu().numpy(),
            rtol=1e-4,
            atol=0.25,
        )


def test_packaged_run_deployment_starts_offline_and_loads_onnx_model():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_package_script_smoke_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        script_path = package_path / "scripts" / "run_deployment.py"

        result = _run_package_script(package_path, script_path.name)

        output = result.stdout or ""
        assert result.returncode == 0, output
        assert "Model loaded. Ready for inference." in output
        assert str(package_path / "models" / "model.onnx") in output


def test_packaged_verify_deployment_starts_offline_and_validates_package():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_script_smoke_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode == 0, output
        assert "Verifying deployment environment" in output
        assert "Models directory found" in output
        assert "Deployment runner smoke succeeded" in output
        assert "Model loaded. Ready for inference." in output


def test_packaged_verify_deployment_returns_nonzero_for_broken_package():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_script_broken_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        shutil.move(str(package_path / "models"), str(package_path / "models_missing"))

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert "Models directory not found" in output


def test_packaged_verify_deployment_reports_runner_exit_failure():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_runner_failure_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        (package_path / "scripts" / "run_deployment.py").write_text(
            "import sys\nprint('runner failure marker')\nraise SystemExit(7)\n",
            encoding="utf-8",
        )

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert "Deployment runner smoke failed with exit code 7" in output
        assert "runner failure marker" in output


def test_packaged_verify_deployment_reports_runner_timeout():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_runner_timeout_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        (package_path / "scripts" / "run_deployment.py").write_text(
            "import time\nprint('runner timeout marker', flush=True)\ntime.sleep(10)\n",
            encoding="utf-8",
        )

        result = _run_package_script(
            package_path,
            "verify_deployment.py",
            env_overrides={"YOLO_VERIFY_RUNNER_TIMEOUT_SEC": "1"},
        )
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert "Deployment runner timed out after 1.0 seconds" in output
        assert "runner timeout marker" in output


def test_packaged_verify_deployment_reports_missing_ultralytics_without_traceback():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_missing_ultralytics_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        (package_path / "scripts" / "ultralytics.py").write_text(
            "raise ImportError('simulated missing ultralytics')\n",
            encoding="utf-8",
        )

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert "Ultralytics NOT FOUND: simulated missing ultralytics" in output
        assert "Traceback" not in output


@pytest.mark.parametrize(
    ("mutate_package", "expected_message"),
    [
        (
            lambda package_path: (package_path / "models" / "model.onnx").unlink(),
            "Expected model artifact not found",
        ),
        (
            lambda package_path: (package_path / "configs" / "config.yaml").unlink(),
            "Config file not found",
        ),
        (
            lambda package_path: (package_path / "configs" / "config.yaml").write_text(
                "deployment: [unterminated",
                encoding="utf-8",
            ),
            "Config file is not valid YAML",
        ),
        (
            lambda package_path: (package_path / "scripts" / "run_deployment.py").unlink(),
            "Deployment runner not found",
        ),
    ],
)
def test_packaged_verify_deployment_rejects_incomplete_package(mutate_package, expected_message):
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_script_incomplete_") as work_dir:
        _deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        mutate_package(package_path)

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert expected_message in output


def test_unified_deployer_exports_real_openvino_and_packages_artifact():
    _require_optional_smoke("YOLO_RUN_OPENVINO_EXPORT_SMOKE", "OpenVINO")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_openvino_smoke_") as work_dir:
        work = Path(work_dir)
        from yolov8.utils.openvino_availability import is_openvino_available

        if not is_openvino_available():
            pytest.skip("OpenVINO runtime is not available")

        deployer, package_path = _create_real_deployment_package(project_root, work, export_format="openvino")

        packaged_model = package_path / "models" / "model_openvino_model"
        validation = deployer.validate_deployment_package(str(package_path))

        assert package_path.is_dir()
        assert packaged_model.is_dir()
        assert any(packaged_model.iterdir())
        assert (package_path / "configs" / "config.yaml").is_file()
        assert (package_path / "scripts" / "run_deployment.py").is_file()
        assert validation["valid"], validation

        result = _run_package_script(package_path, "verify_deployment.py", timeout=180)
        output = result.stdout or ""
        assert result.returncode == 0, output
        assert "Deployment runner smoke succeeded" in output
        assert str(packaged_model) in output
        _assert_exported_model_runs_inference(
            packaged_model,
            project_root,
            imgsz=640,
            device="cpu",
        )


def test_unified_deployer_exports_real_tensorrt_and_packages_artifact():
    _require_optional_smoke("YOLO_RUN_TENSORRT_EXPORT_SMOKE", "TensorRT")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_tensorrt_smoke_") as work_dir:
        work = Path(work_dir)
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available for TensorRT export")
        _require_tensorrt_runtime()

        deployer, package_path = _create_real_deployment_package(project_root, work, export_format="tensorrt")

        packaged_model = package_path / "models" / "model.engine"
        validation = deployer.validate_deployment_package(str(package_path))

        assert package_path.is_dir()
        assert packaged_model.is_file()
        assert packaged_model.stat().st_size > 0
        assert (package_path / "configs" / "config.yaml").is_file()
        assert (package_path / "scripts" / "run_deployment.py").is_file()
        assert validation["valid"], validation
        _assert_exported_model_runs_inference(
            packaged_model,
            project_root,
            imgsz=32,
            device=0,
        )


def test_gui_export_thread_exports_real_onnx_artifact():
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_gui_export_smoke_") as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)

        from yolov8.gui.widgets.export_page_helpers import _ExportThread

        thread = _ExportThread(
            model_path=str(model_path),
            fmt="onnx",
            imgsz=32,
            half=False,
        )
        results = []
        errors = []
        thread.result_ready.connect(results.append)
        thread.error_occurred.connect(errors.append)

        thread.run()

        assert errors == []
        assert len(results) == 1
        exported = Path(results[0])
        assert exported.is_file()
        assert exported.suffix.lower() == ".onnx"
        assert exported.stat().st_size > 0


def test_gui_deploy_thread_exports_packages_verifies_and_updates_page(qtbot, monkeypatch):
    _require_optional_smoke("YOLO_RUN_GUI_DEPLOY_THREAD_SMOKE", "GUI deploy thread")
    pytest.importorskip("onnxruntime", reason="ONNX Runtime is required for GUI deploy verification smoke")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_gui_deploy_thread_smoke_") as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)
        config_path = _write_deploy_smoke_config(project_root, work, export_format="onnx")
        monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))

        from yolov8.gui.widgets.deploy_page import DeployPage
        from yolov8.gui.widgets.deploy_page_helpers import _DeployThread

        page = DeployPage()
        qtbot.addWidget(page)

        thread = _DeployThread(
            model_path=str(model_path),
            platform="edge",
            use_onnx=True,
            use_trt=False,
            use_fp16=False,
            run_benchmark=False,
        )
        finished = []
        verifications = []
        errors = []
        thread.finished_ok.connect(lambda path, size_mb: finished.append((path, size_mb)))
        thread.finished_ok.connect(page._on_deploy_done)
        thread.verification_ready.connect(verifications.append)
        thread.verification_ready.connect(page._on_deploy_verification)
        thread.error_occurred.connect(errors.append)

        thread.run()
        page._on_deploy_finished()

        assert errors == []
        assert len(finished) == 1
        package_path = Path(finished[0][0])
        assert package_path.is_dir()
        assert (package_path / "models" / "model.onnx").is_file()
        assert len(verifications) == 1
        verification = verifications[0]
        output = verification.get("output", "")
        assert verification["status"] == "success", output
        assert verification["exit_code"] == 0
        assert "[OK] ONNX Runtime found" in output
        assert "Deployment runner smoke succeeded" in output
        assert "Verified" in page._deploy_status_lbl.text()
        assert "Deployment package verification:" in page._deploy_log.toPlainText()
        assert "[OK] ONNX Runtime found" in page._deploy_log.toPlainText()
        checklist_items = [
            page._deploy_verification_list.item(index).text()
            for index in range(page._deploy_verification_list.count())
        ]
        checklist_text = "\n".join(checklist_items)
        assert page._deploy_verification_list.count() > 0
        assert "[OK] Config file parsed" in checklist_text
        assert "[OK] ONNX Runtime found" in checklist_text
        assert "[OK] Deployment runner smoke succeeded" in checklist_text
        assert not any(item.startswith("[ERROR]") for item in checklist_items)
