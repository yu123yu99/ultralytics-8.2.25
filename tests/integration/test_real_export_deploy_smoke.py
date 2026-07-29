import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import pytest
import psutil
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
    script_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    env = _offline_subprocess_env()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [
            sys.executable,
            str(package_path / "scripts" / script_name),
            *script_args,
        ],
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

        result = _run_package_script(
            package_path,
            script_path.name,
            script_args=("--verify-only",),
        )

        output = result.stdout or ""
        assert result.returncode == 0, output
        assert "Model load verification succeeded." in output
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
        assert "Model load verification succeeded." in output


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
        deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        (package_path / "scripts" / "run_deployment.py").write_text(
            "import sys\nprint('runner failure marker')\nraise SystemExit(7)\n",
            encoding="utf-8",
        )
        deployer.packager._create_manifest(package_path)

        result = _run_package_script(package_path, "verify_deployment.py")
        output = result.stdout or ""

        assert result.returncode != 0, output
        assert "Deployment runner smoke failed with exit code 7" in output
        assert "runner failure marker" in output


def test_packaged_verify_deployment_reports_runner_timeout():
    _require_optional_smoke("YOLO_RUN_PACKAGE_SCRIPT_SMOKE", "deployment package script")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_verify_runner_timeout_") as work_dir:
        deployer, package_path = _create_real_deployment_package(project_root, Path(work_dir))
        (package_path / "scripts" / "run_deployment.py").write_text(
            "import time\nprint('runner timeout marker', flush=True)\ntime.sleep(10)\n",
            encoding="utf-8",
        )
        deployer.packager._create_manifest(package_path)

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
        export_meta_files = list((work / "runs" / "detect" / "export").glob("*.meta.json"))
        assert len(export_meta_files) == 1
        export_meta = json.loads(export_meta_files[0].read_text(encoding="utf-8"))
        source_engine = Path(export_meta["artifacts"]["tensorrt"])
        source_engine_mtime = source_engine.stat().st_mtime_ns
        reused_engine = Path(
            deployer.optimize_model(str(work / "yolov8n.pt"), run_benchmark=False)
        )
        inventory = json.loads((work / "inventory.json").read_text(encoding="utf-8"))
        inventory_entry = inventory[source_engine.name]
        from yolov8.deployment.tensorrt_validation import (
            load_tensorrt_validation_settings,
            validate_tensorrt_engine,
        )
        from yolov8.deployment.export_cache import (
            EXPORT_CACHE_SCHEMA_VERSION,
        )

        engine_validation = validate_tensorrt_engine(
            packaged_model,
            load_tensorrt_validation_settings(deployer.config_manager),
        )

        assert package_path.is_dir()
        assert packaged_model.is_file()
        assert packaged_model.stat().st_size > 0
        assert reused_engine.resolve() == source_engine.resolve()
        assert reused_engine.stat().st_mtime_ns == source_engine_mtime
        assert export_meta["schema_version"] == EXPORT_CACHE_SCHEMA_VERSION
        runtime_fingerprint = export_meta["runtime_fingerprints"]["tensorrt"]
        assert runtime_fingerprint["tensorrt_version"]
        assert runtime_fingerprint["cuda_runtime_version"]
        assert runtime_fingerprint["gpu_name"]
        assert runtime_fingerprint["gpu_compute_capability"]
        assert inventory_entry["artifact_metadata"]["runtime_fingerprint"] == runtime_fingerprint
        assert (package_path / "configs" / "config.yaml").is_file()
        assert (package_path / "scripts" / "run_deployment.py").is_file()
        assert validation["valid"], validation
        assert engine_validation.input_count >= 1
        assert engine_validation.output_count >= 1
        assert engine_validation.context_created is True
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


def test_gui_field_package_thread_creates_real_transactional_package(
    monkeypatch,
):
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(
        prefix="yolo_real_field_package_smoke_"
    ) as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)
        config_data = yaml.safe_load(
            (project_root / "config.yaml").read_text(encoding="utf-8")
        )
        config_data["deployment"]["field_package"] = {
            "output_dir": str(work / "deliveries"),
            "include_health": False,
            "compress": True,
        }
        config_path = work / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(config_data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        config_before = config_path.read_bytes()
        monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))

        from yolov8.gui.widgets.deploy_page_helpers import _FieldPackageThread

        thread = _FieldPackageThread(str(model_path))
        results = []
        errors = []
        thread.finished_ok.connect(results.append)
        thread.error_occurred.connect(errors.append)

        thread.run()

        assert errors == []
        assert len(results) == 1
        package = results[0]
        package_dir = Path(package.package_dir)
        manifest = json.loads(
            (package_dir / "manifest.json").read_text(encoding="utf-8")
        )
        assert (package_dir / manifest["model"]).is_file()
        assert Path(package.zip_path).is_file()
        assert config_path.read_bytes() == config_before
        assert not (work / "deliveries" / ".yolov8_deploy_aux_staging").exists()


def test_gui_trt_tune_cancels_real_backend_and_preserves_stable_engine(
    qtbot,
    monkeypatch,
):
    _require_optional_smoke(
        "YOLO_RUN_DEPLOY_AUX_TRT_CANCEL_SMOKE",
        "GUI TensorRT tune cancellation",
    )
    _require_optional_smoke("YOLO_RUN_TENSORRT_EXPORT_SMOKE", "TensorRT")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available for TensorRT tuning cancellation")
    _require_tensorrt_runtime()

    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(
        prefix="yolo_real_gui_trt_tune_cancel_"
    ) as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)
        image_path = work / "test.jpg"
        from PIL import Image

        Image.new("RGB", (32, 32), color=(0, 0, 0)).save(image_path)
        stable_engine = work / "yolov8n.fp16.engine"
        stable_engine.write_bytes(b"stable-engine")
        config_data = yaml.safe_load(
            (project_root / "config.yaml").read_text(encoding="utf-8")
        )
        config_data["deployment"]["tensorrt_tuning"] = {
            "workspace_sizes_gb": [2],
            "warmup_runs": 1,
        }
        config_path = work / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(config_data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        config_before = config_path.read_bytes()
        monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))

        from yolov8.gui.widgets.deploy_page_helpers import _TRTTuneThread

        thread = _TRTTuneThread(
            str(model_path), str(image_path), ["fp16"], 1
        )
        logs = []
        cancelled = []
        results = []
        errors = []
        thread.log_line.connect(logs.append)
        thread.cancelled.connect(lambda: cancelled.append(True))
        thread.finished_ok.connect(results.append)
        thread.error_occurred.connect(errors.append)

        thread.start()
        try:
            qtbot.waitUntil(
                lambda: any("[10%]" in line for line in logs),
                timeout=90_000,
            )
            assert any(
                "yolov8.gui.widgets.deploy_aux_subprocess_entry"
                in " ".join(process.info.get("cmdline") or [])
                for process in psutil.process_iter(["cmdline"])
            )

            started = time.perf_counter()
            thread.request_stop()
            qtbot.waitUntil(lambda: not thread.isRunning(), timeout=10_000)
            elapsed = time.perf_counter() - started
            qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)
            qtbot.waitUntil(
                lambda: not any(
                    "yolov8.gui.widgets.deploy_aux_subprocess_entry"
                    in " ".join(process.info.get("cmdline") or [])
                    for process in psutil.process_iter(["cmdline"])
                ),
                timeout=5_000,
            )

            assert elapsed < 5.0
            assert cancelled == [True]
            assert results == []
            assert errors == []
            assert stable_engine.read_bytes() == b"stable-engine"
            assert config_path.read_bytes() == config_before
            assert not (work / ".yolov8_deploy_aux_staging").exists()
        finally:
            if thread.isRunning():
                thread.request_stop()
                thread.wait(5_000)


def test_gui_deploy_thread_exports_packages_verifies_and_updates_page(qtbot, monkeypatch):
    _require_optional_smoke("YOLO_RUN_GUI_DEPLOY_THREAD_SMOKE", "GUI deploy thread")
    pytest.importorskip("onnxruntime", reason="ONNX Runtime is required for GUI deploy verification smoke")
    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="yolo_real_gui_deploy_thread_smoke_") as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)
        config_path = _write_deploy_smoke_config(project_root, work, export_format="onnx")
        config_before = config_path.read_bytes()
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
        assert config_path.read_bytes() == config_before


@pytest.mark.parametrize("export_format", ["onnx", "tensorrt"])
def test_gui_deploy_thread_cancels_real_backend_and_preserves_stable_package(
    qtbot,
    monkeypatch,
    export_format,
):
    _require_optional_smoke(
        "YOLO_RUN_GUI_DEPLOY_CANCEL_SMOKE",
        "GUI deployment cancellation",
    )
    if export_format == "tensorrt":
        _require_optional_smoke("YOLO_RUN_TENSORRT_EXPORT_SMOKE", "TensorRT")
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available for TensorRT export cancellation")
        _require_tensorrt_runtime()

    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(
        prefix=f"yolo_real_gui_{export_format}_cancel_"
    ) as work_dir:
        work = Path(work_dir)
        model_path = _copy_smoke_model(project_root, work)
        config_path = _write_deploy_smoke_config(
            project_root,
            work,
            export_format=export_format,
        )
        config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config_data["deployment"]["validate_after_deploy"] = False
        config_path.write_text(
            yaml.safe_dump(config_data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        config_before = config_path.read_bytes()
        package_root = work / "deploy_packages"
        stable_package = package_root / f"real_{export_format}_smoke_package"
        stable_package.mkdir(parents=True)
        stable_marker = stable_package / "stable.txt"
        stable_marker.write_text("stable", encoding="utf-8")
        monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))

        from yolov8.gui.widgets.deploy_page_helpers import _DeployThread

        thread = _DeployThread(
            model_path=str(model_path),
            platform="edge",
            use_onnx=export_format == "onnx",
            use_trt=export_format == "tensorrt",
            use_fp16=False,
            run_benchmark=False,
        )
        logs = []
        cancelled = []
        results = []
        errors = []
        thread.log_line.connect(logs.append)
        thread.cancelled.connect(cancelled.append)
        thread.finished_ok.connect(lambda path, size: results.append((path, size)))
        thread.error_occurred.connect(errors.append)

        backend_marker = "导出为ONNX" if export_format == "onnx" else "导出为TensorRT"
        thread.start()
        try:
            qtbot.waitUntil(
                lambda: any(backend_marker in line for line in logs),
                timeout=90_000,
            )
            active_pids = [
                process.info["pid"]
                for process in psutil.process_iter(["pid", "cmdline"])
                if "yolov8.gui.widgets.deploy_subprocess_entry"
                in " ".join(process.info.get("cmdline") or [])
            ]
            assert active_pids

            started = time.perf_counter()
            thread.request_stop()
            qtbot.waitUntil(lambda: not thread.isRunning(), timeout=10_000)
            elapsed = time.perf_counter() - started
            qtbot.waitUntil(
                lambda: not any(
                    "yolov8.gui.widgets.deploy_subprocess_entry"
                    in " ".join(process.info.get("cmdline") or [])
                    for process in psutil.process_iter(["cmdline"])
                ),
                timeout=5_000,
            )

            assert elapsed < 5.0
            assert cancelled == [""]
            assert results == []
            assert errors == []
            assert stable_marker.read_text(encoding="utf-8") == "stable"
            assert not (package_root / ".yolov8_deploy_staging").exists()
            assert config_path.read_bytes() == config_before
        finally:
            if thread.isRunning():
                thread.request_stop()
                thread.wait(10_000)
