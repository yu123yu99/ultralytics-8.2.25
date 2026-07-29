# -*- coding: utf-8 -*-
"""
Deployment packaging utilities.
Handles creation of deployment packages, scripts, and validation.
"""
import hashlib
import json
import os
import shutil
import logging
from typing import Optional, Any, List
from pathlib import Path, PurePosixPath
from uuid import uuid4
import zipfile

import yaml

from yolov8.deployment.packaging_config import (
    resolve_deployment_inference_config,
    resolve_package_build_config,
)
from yolov8.deployment.package_transaction import (
    DeploymentPackageTransaction,
    PackageTransactionSettings,
)
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock
from yolov8.utils.config import ConfigManager, config as global_config
from yolov8.utils.common.file import safe_copy_file
from yolov8.utils.system.runtime_defaults import config_get


_RUNTIME_DIRECTORY_SUFFIXES = (
    "_openvino_model",
    "_saved_model",
    "_web_model",
    "_paddle_model",
    "_ncnn_model",
    "_imx_model",
    "_rknn_model",
    "_executorch_model",
    "_axelera_model",
)
_PACKAGE_MANIFEST_FILENAME = "manifest.sha256.json"


class DeploymentPackager:
    """Helper class for creating deployment packages."""

    def __init__(
        self, 
        config_manager: ConfigManager, 
        logger: logging.Logger,
        device_detector: Optional[Any] = None
    ):
        self.config = config_manager
        self.logger = logger
        self.device_detector = device_detector

    def _config_value(self, key: str) -> Any:
        marker = object()
        value = config_get(self.config, key, marker)
        if value is marker:
            value = config_get(global_config, key, marker)
        if value is marker:
            raise ValueError(f"Missing required deployment configuration: {key}")
        return value

    def _inference_config(self) -> dict[str, Any]:
        return resolve_deployment_inference_config(self.config).to_dict()

    @staticmethod
    def _validate_package_name(package_name: str) -> str:
        if not isinstance(package_name, str) or not package_name.strip():
            raise ValueError("package_name must be a non-empty string")
        name = package_name.strip()
        path = Path(name)
        if path.is_absolute() or path.name != name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("package_name must be a simple directory name")
        return name

    @staticmethod
    def _validate_model_path(optimized_model: Any) -> Path:
        if isinstance(optimized_model, os.PathLike):
            optimized_model = os.fspath(optimized_model)
        if not isinstance(optimized_model, str) or not optimized_model.strip():
            raise ValueError("optimized_model must be a non-empty path")

        model_path = Path(optimized_model).expanduser()
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        if not model_path.is_file() and not model_path.is_dir():
            raise ValueError("optimized_model must point to a file or directory")
        return model_path

    @staticmethod
    def _resolve_package_root(package_dir: Any) -> Path:
        if isinstance(package_dir, os.PathLike):
            try:
                package_dir = os.fspath(package_dir)
            except (TypeError, ValueError) as exc:
                raise ValueError("deployment.package_dir is not a valid path") from exc
        if not isinstance(package_dir, str) or not package_dir.strip():
            raise ValueError("deployment.package_dir must be a non-empty path")
        try:
            package_root = Path(package_dir.strip()).expanduser()
        except (TypeError, ValueError) as exc:
            raise ValueError("deployment.package_dir is not a valid path") from exc
        if package_root.exists() and not package_root.is_dir():
            raise NotADirectoryError(
                f"deployment.package_dir is not a directory: {package_root}"
            )
        return package_root

    def create_package(
        self, 
        optimized_model: str,
        package_name: str = "yolov8_deploy_package",
        include_dependencies: bool = True,
        compress: bool = False
    ) -> str:
        """
        Create complete deployment package.
        
        Args:
            optimized_model: Path to the optimized model file
            package_name: Name of the package directory
            include_dependencies: Whether to include requirements.txt
            compress: Whether to create a zip archive
            
        Returns:
            Path to the created package (or zip file)
        """
        package_name = self._validate_package_name(package_name)
        optimized_model_path = self._validate_model_path(optimized_model)
        self.logger.info("Starting deployment package creation...")

        build_config = resolve_package_build_config(self.config)
        dep_root = self._resolve_package_root(build_config.package_dir)
        dep_root = Path(dep_root)
        dep_root.mkdir(parents=True, exist_ok=True)
        package_path = dep_root / package_name

        with interprocess_file_lock(
            dep_root / build_config.lock_filename,
            timeout_ms=build_config.lock_timeout_ms,
            poll_ms=build_config.lock_poll_ms,
        ):
            transaction = DeploymentPackageTransaction(
                package_path,
                PackageTransactionSettings(
                    filesystem_retry_attempts=build_config.filesystem_retry_attempts,
                    filesystem_retry_delay_seconds=(
                        build_config.filesystem_retry_delay_seconds
                    ),
                ),
            )
            with transaction as staging_path:
                model_dest = staging_path / "models"
                script_dest = staging_path / "scripts"
                config_dest = staging_path / "configs"
                for dir_path in (
                    model_dest,
                    script_dest,
                    config_dest,
                ):
                    dir_path.mkdir(parents=True, exist_ok=True)

                model_filename, model_ext = self._copy_model(
                    optimized_model_path, model_dest
                )
                self._copy_config(config_dest)
                if include_dependencies:
                    self._write_dependencies(
                        staging_path,
                        model_ext=model_ext,
                        model_filename=model_filename,
                    )

                self._create_deployment_script(
                    script_dest, model_filename, model_ext
                )
                self._create_verification_script(
                    script_dest, model_filename, model_ext
                )
                self._create_install_script(staging_path, script_dest)
                self._create_readme(script_dest)
                self._create_manifest(staging_path)

                validation_result = self.validate_package(
                    staging_path,
                    require_manifest=True,
                )
                if not validation_result["valid"]:
                    self._report_validation_issues(validation_result)
                    details = "; ".join(
                        validation_result.get("critical_issues", [])
                    )
                    raise RuntimeError(
                        f"Deployment package validation failed: {details}"
                    )
                transaction.commit(self._verify_committed_package_access)

            if compress:
                return self._compress_package(
                    package_path, dep_root, package_name
                )
            stale_archive = Path(f"{package_path}.zip")
            if stale_archive.exists():
                stale_archive.unlink()

        self.logger.info(f"Deployment package created: {package_path}")
        return package_path

    @staticmethod
    def _verify_committed_package_access(package_path: Path) -> None:
        package_path.stat()
        for child_name in ("models", "scripts", "configs"):
            child = package_path / child_name
            child.stat()
            if not child.is_dir():
                raise RuntimeError(
                    f"Committed deployment package entry is not a directory: {child}"
                )

    def _copy_model(self, optimized_model: Any, dest_dir: str) -> tuple:
        """Copy model file(s) to destination."""
        model_ext = '.pt'
        model_filename = "model.pt"
        
        path_obj = Path(optimized_model)
        if path_obj.exists():
            if path_obj.is_file():
                ext = path_obj.suffix.lower()
                model_ext = ext
                if model_ext in ['.pt', '.pth']:
                    model_filename = "model.pt"
                elif model_ext == '.onnx':
                    model_filename = "model.onnx"
                elif model_ext == '.engine':
                    model_filename = "model.engine"
                elif model_ext == '.torchscript':
                    model_filename = "model.torchscript"
                else:
                    model_filename = f"model{ext}"
                    self.logger.warning(f"Unknown model format: {ext}, keeping extension")
                
                shutil.copy2(str(path_obj), (Path(dest_dir) / model_filename))
                self.logger.info(f"Copied model file: {optimized_model}")
            else:
                # Directory backends are identified by a runtime-specific suffix.
                source_name = path_obj.name.lower()
                runtime_suffix = next(
                    (
                        suffix
                        for suffix in _RUNTIME_DIRECTORY_SUFFIXES
                        if source_name == suffix.removeprefix("_")
                        or source_name.endswith(suffix)
                    ),
                    "",
                )
                if not runtime_suffix and any(path_obj.glob("*.xml")):
                    runtime_suffix = "_openvino_model"
                model_filename = f"model{runtime_suffix}" if runtime_suffix else "model"
                model_ext = "dir"
                dest_path = (Path(dest_dir) / model_filename)
                if os.path.exists(dest_path):
                    shutil.rmtree(dest_path)
                shutil.copytree(str(path_obj), dest_path)
                self.logger.info(f"Copied model directory: {optimized_model}")
        else:
            raise FileNotFoundError(f"Model artifact not found: {optimized_model}")
            
        return model_filename, model_ext

    def _copy_config(self, dest_dir: str):
        """Write only settings required by the standalone package runtime."""
        runner_timeout = resolve_package_build_config(
            self.config
        ).verify_runner_timeout_sec
        payload = {
            "deployment": {
                "inference": self._inference_config(),
                "verify_runner_timeout_sec": runner_timeout,
            }
        }
        config_path = Path(dest_dir) / "config.yaml"
        with config_path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(payload, stream, allow_unicode=True, sort_keys=False)

    def _write_dependencies(
        self,
        package_path: str,
        model_ext: str | None = None,
        model_filename: str = "",
    ):
        """Write requirements.txt."""
        requirements_path = (Path(package_path) / "requirements.txt")
        # Try to copy project requirements
        if not safe_copy_file("requirements.txt", requirements_path, overwrite=True):
            all_deps = self._build_fallback_dependencies()
            with open(requirements_path, "w", encoding="utf-8") as f:
                f.write("\n".join(all_deps))

        runtime_spec = self._backend_runtime_spec(model_ext or "", model_filename)
        requirement_key = runtime_spec[3] if runtime_spec is not None else None
        if requirement_key:
            backend_requirement = str(self._config_value(requirement_key)).strip()
            if not backend_requirement:
                raise ValueError(f"Backend requirement configuration is empty: {requirement_key}")
            existing = requirements_path.read_text(encoding="utf-8")
            if backend_requirement not in {line.strip() for line in existing.splitlines()}:
                separator = "" if existing.endswith("\n") or not existing else "\n"
                with requirements_path.open("a", encoding="utf-8") as stream:
                    stream.write(f"{separator}{backend_requirement}\n")

    def _build_fallback_dependencies(self) -> List[str]:
        """Build fallback requirements from the unified project config."""
        expected_version = str(
            self.config.get(
                "project_health.expected_ultralytics_version",
                self.config.get("version", ""),
            )
            or ""
        ).strip()
        ultralytics_requirement = (
            f"ultralytics=={expected_version}" if expected_version else "ultralytics"
        )
        return [
            ultralytics_requirement,
            "opencv-python",
            "numpy",
            "PySide6",
            "psutil",
        ]

    @staticmethod
    def _backend_runtime_spec(model_ext: str, model_filename: str) -> tuple[str, str, str, str] | None:
        if model_ext == ".onnx":
            return (
                "onnxruntime",
                "ONNX Runtime",
                "onnxruntime",
                "deployment.runtime_requirements.onnx",
            )
        if model_ext == ".engine":
            return (
                "tensorrt",
                "TensorRT Runtime",
                "tensorrt",
                "deployment.runtime_requirements.tensorrt",
            )
        if model_ext == "dir" and model_filename.endswith("_openvino_model"):
            return (
                "openvino",
                "OpenVINO Runtime",
                "openvino",
                "deployment.runtime_requirements.openvino",
            )
        return None

    def _create_deployment_script(self, script_dir: str, model_filename: str, model_ext: str):
        """Create run_deployment.py script."""
        # This function generates a large script. 
        # For brevity in this refactor, I will place the template string generation here.
        # Ideally this template is in a resource file, but code-in-code is fine for now.
        
        device_specific_params = ""
        
        # Get device info from detector if available
        if self.device_detector:
             try:
                 # Attempt to use public methods of DeviceDetector if they return info
                 # Assuming get_device_info/get_recommended_config exist as seen in original code
                 if hasattr(self.device_detector, 'get_recommended_config'):
                     config = self.device_detector.get_recommended_config()
                     if config:
                         imgsz = config.get('recommended_imgsz', 640)
                         batch_size = config.get('recommended_batch_size', 1)
                         conf = config.get('recommended_conf_threshold', 0.25)
                         device_specific_params = f"""# Device specific params (Auto-detected)
recommended_imgsz = {imgsz}
recommended_batch_size = {batch_size}
recommended_conf = {conf}
print(f"Device recommended: imgsz={{recommended_imgsz}}, batch={{recommended_batch_size}}, conf={{recommended_conf}}")"""
             except Exception as e:
                 self.logger.warning(f"Failed to get device info: {e}")

        # Model loading code blocks
        load_code = self._get_model_load_code(model_ext, model_filename)
        
        script_content = self._get_deployment_script_template().format(
            model_ext=model_ext,
            model_filename=model_filename,
            model_load_code=load_code,
            device_specific_params=device_specific_params if device_specific_params else '# No device-specific params configured'
        )

        with open((Path(script_dir) / "run_deployment.py"), "w", encoding="utf-8") as f:
            f.write(script_content)

    def _get_model_load_code(self, model_ext: str, model_filename: str = "") -> str:
        """Get the code snippet for loading the model based on extension."""
        loaders = {
            '.onnx': '''    # Load ONNX model
    try:
        import onnxruntime
        print(f"[OK] ONNX Runtime version: {onnxruntime.__version__}")
        model = YOLO(model_path)
        print(f"[OK] Loaded ONNX model: {model_path}")
    except Exception as e:
        print(f"[ERROR] Failed to load ONNX model: {e}")
        return None''',
            '.engine': '''    # Load TensorRT Engine
    try:
        import tensorrt as trt
        print(f"[OK] TensorRT Runtime version: {trt.__version__}")
        model = YOLO(model_path)
        print("[OK] TensorRT engine loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load TensorRT engine: {e}")
        return None''',
            'dir': '''    # Load OpenVINO model
    try:
        import openvino
        print(f"[OK] OpenVINO Runtime version: {openvino.__version__}")
        model = YOLO(model_path)
        print("[OK] OpenVINO model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load OpenVINO model: {e}")
        return None''',
        }
        if model_ext == "dir" and self._backend_runtime_spec(model_ext, model_filename) is None:
            return '''    # Load an Ultralytics directory backend
    try:
        model = YOLO(model_path)
        print("[OK] Directory model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load directory model: {e}")
        return None'''

        return loaders.get(model_ext, '''    # Load PyTorch model
    try:
        import torch
        print(f"[OK] PyTorch version: {torch.__version__}")
        model = YOLO(model_path)
        print("[OK] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None''')

    def _create_verification_script(self, script_dir: str, model_filename: str, model_ext: str):
        """Create verify_deployment.py."""
        runtime_spec = self._backend_runtime_spec(model_ext, model_filename)
        verifier_runtime = runtime_spec[:3] if runtime_spec is not None else None
        default_runner_timeout_sec = resolve_package_build_config(
            self.config
        ).verify_runner_timeout_sec

        script_content = f'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 Deployment Verification Tool
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

EXPECTED_MODEL_FILENAME = {model_filename!r}
EXPECTED_MODEL_EXT = {model_ext!r}
DEFAULT_RUNNER_TIMEOUT_SEC = {default_runner_timeout_sec!r}
EXPECTED_BACKEND_RUNTIME = {verifier_runtime!r}


def _package_dir():
    return Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_manifest(package_dir):
    manifest_path = package_dir / "manifest.sha256.json"
    if not manifest_path.is_file():
        print("[ERROR] Package manifest not found: %s" % manifest_path)
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print("[ERROR] Package manifest is invalid: %s" % exc)
        return False
    files = payload.get("files") if isinstance(payload, dict) else None
    if (
        not isinstance(files, dict)
        or payload.get("schema_version") != 1
        or payload.get("algorithm") != "sha256"
    ):
        print("[ERROR] Package manifest schema is invalid")
        return False

    expected = set(files)
    actual = {{
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file() and path.name != "manifest.sha256.json"
    }}
    if actual != expected:
        print("[ERROR] Package file inventory does not match the manifest")
        return False

    root = package_dir.resolve()
    for relative_text, metadata in files.items():
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            print("[ERROR] Unsafe package manifest path: %s" % relative_text)
            return False
        target = package_dir / relative
        try:
            target.resolve(strict=True).relative_to(root)
        except Exception:
            print("[ERROR] Manifest file is missing or unsafe: %s" % relative_text)
            return False
        if target.is_symlink() or not target.is_file():
            print("[ERROR] Manifest entry is not a regular file: %s" % relative_text)
            return False
        if target.stat().st_size != metadata.get("size"):
            print("[ERROR] Manifest size mismatch: %s" % relative_text)
            return False
        if _sha256_file(target) != metadata.get("sha256"):
            print("[ERROR] Manifest checksum mismatch: %s" % relative_text)
            return False

    print("[OK] Package manifest verified: %s" % manifest_path)
    return True


def _check_environment():
    ok = True

    try:
        import ultralytics
        print("[OK] Ultralytics found: %s" % getattr(ultralytics, "__version__", "unknown"))
    except ImportError as exc:
        print("[ERROR] Ultralytics NOT FOUND: %s" % exc)
        ok = False

    try:
        import cv2
        print("[OK] OpenCV found: %s" % cv2.__version__)
    except ImportError:
        print("[ERROR] OpenCV NOT FOUND. Detection may fail.")
        ok = False

    try:
        import torch
        print("[OK] PyTorch found: %s" % torch.__version__)
        print("[OK] CUDA Available: %s" % torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                print("[OK] GPU: %s" % torch.cuda.get_device_name(0))
            except Exception as exc:
                print("[WARN] GPU name unavailable: %s" % exc)
    except ImportError:
        print("[ERROR] PyTorch NOT FOUND.")
        ok = False

    return ok


def _check_backend_runtime():
    runtime = EXPECTED_BACKEND_RUNTIME
    if runtime is None:
        return True

    module_name, runtime_name, package_name = runtime
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        print("[ERROR] %s NOT FOUND: %s" % (runtime_name, exc))
        print("Install with: pip install %s" % package_name)
        return False

    version = getattr(module, "__version__", "unknown")
    print("[OK] %s found: %s" % (runtime_name, version))
    return True


def _check_model_artifact(package_dir):
    models_dir = package_dir / "models"
    if not models_dir.exists():
        print("[ERROR] Models directory not found")
        return False

    print("[OK] Models directory found")
    model_path = models_dir / EXPECTED_MODEL_FILENAME
    if EXPECTED_MODEL_EXT == "dir":
        if not model_path.is_dir() or not any(model_path.iterdir()):
            print("[ERROR] Expected model artifact not found: %s" % model_path)
            return False
    else:
        if not model_path.is_file():
            print("[ERROR] Expected model artifact not found: %s" % model_path)
            return False
        if model_path.stat().st_size <= 0:
            print("[ERROR] Expected model artifact is empty: %s" % model_path)
            return False

    print("[OK] Model artifact found: %s" % model_path)
    return True


def _check_config(package_dir):
    config_path = package_dir / "configs" / "config.yaml"
    if not config_path.is_file():
        print("[ERROR] Config file not found: %s" % config_path)
        return False, {{}}

    try:
        import yaml
    except ImportError:
        print("[ERROR] PyYAML is required to read config.yaml")
        return False, {{}}

    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print("[ERROR] Config file is not valid YAML: %s" % exc)
        return False, {{}}

    if data is not None and not isinstance(data, dict):
        print("[ERROR] Config file must contain a YAML mapping")
        return False, {{}}

    print("[OK] Config file parsed: %s" % config_path)
    return True, data or {{}}


def _check_scripts(package_dir):
    runner = package_dir / "scripts" / "run_deployment.py"
    if not runner.is_file():
        print("[ERROR] Deployment runner not found: %s" % runner)
        return False

    print("[OK] Deployment runner found: %s" % runner)
    return True


def _positive_float(value, fallback):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if parsed <= 0:
        return fallback
    return parsed


def _runner_timeout_sec(config_data):
    env_timeout = os.environ.get("YOLO_VERIFY_RUNNER_TIMEOUT_SEC")
    if env_timeout not in (None, ""):
        return _positive_float(env_timeout, DEFAULT_RUNNER_TIMEOUT_SEC)

    deployment = config_data.get("deployment") if isinstance(config_data, dict) else {{}}
    if not isinstance(deployment, dict):
        return DEFAULT_RUNNER_TIMEOUT_SEC
    return _positive_float(
        deployment.get("verify_runner_timeout_sec"),
        DEFAULT_RUNNER_TIMEOUT_SEC,
    )


def _print_runner_output(output):
    if not output:
        return
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    text = str(output).strip()
    if text:
        print("Deployment runner output:")
        print(text)


def _check_runner_smoke(package_dir, config_data):
    runner = package_dir / "scripts" / "run_deployment.py"
    timeout_sec = _runner_timeout_sec(config_data)
    env = os.environ.copy()
    for key, value in (
        ("NO_ALBUMENTATIONS_UPDATE", "1"),
        ("ULTRALYTICS_OFFLINE", "1"),
        ("WANDB_DISABLED", "true"),
        ("YOLO_OFFLINE", "1"),
    ):
        env.setdefault(key, value)

    print("Running deployment runner smoke: %s" % runner)
    try:
        result = subprocess.run(
            [sys.executable, str(runner), "--verify-only"],
            cwd=str(package_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        print("[ERROR] Deployment runner timed out after %s seconds" % timeout_sec)
        _print_runner_output(exc.stdout)
        return False

    _print_runner_output(result.stdout)
    if result.returncode != 0:
        print("[ERROR] Deployment runner smoke failed with exit code %s" % result.returncode)
        return False

    print("[OK] Deployment runner smoke succeeded")
    return True


def main():
    print("Verifying deployment environment...")
    package_dir = _package_dir()
    config_ok, config_data = _check_config(package_dir)
    checks = [
        _check_manifest(package_dir),
        _check_environment(),
        _check_backend_runtime(),
        _check_model_artifact(package_dir),
        config_ok,
        _check_scripts(package_dir),
    ]
    if all(checks):
        checks.append(_check_runner_smoke(package_dir, config_data))
    return 0 if all(checks) else 1

if __name__ == "__main__":
    raise SystemExit(main())
'''
        with open((Path(script_dir) / "verify_deployment.py"), "w", encoding="utf-8") as f:
            f.write(script_content)

    def _create_readme(self, script_dir: str):
        """Create README.md."""
        content = (
            "# YOLOv8 Deployment Package\n\n"
            "Run inference with `python scripts/run_deployment.py <source>`. "
            "The source may be an image, video, directory, URL, or camera index.\n"
        )
        with open((Path(os.path.dirname(script_dir)) / "README.md"), "w", encoding='utf-8') as f:
            f.write(content)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _create_manifest(self, package_path: str | Path) -> Path:
        """Write a deterministic integrity manifest for every packaged file."""
        root = Path(package_path)
        files: dict[str, dict[str, Any]] = {}
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise ValueError(f"Package entries must not be symbolic links: {path}")
            if not path.is_file() or path.name == _PACKAGE_MANIFEST_FILENAME:
                continue
            relative = path.relative_to(root).as_posix()
            files[relative] = {
                "size": path.stat().st_size,
                "sha256": self._sha256_file(path),
            }
        if not files:
            raise RuntimeError("Deployment package manifest would be empty")

        manifest_path = root / _PACKAGE_MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "algorithm": "sha256",
                    "files": files,
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest_path

    def _compress_package(self, package_path, root_dir, base_name) -> str:
        target = Path(f"{package_path}.zip")
        temporary_base = Path(root_dir) / f".{base_name}.archive-staging-{uuid4().hex}"
        temporary_archive = Path(f"{temporary_base}.zip")
        try:
            archive = Path(
                shutil.make_archive(
                    str(temporary_base),
                    "zip",
                    root_dir,
                    base_name,
                )
            )
            with zipfile.ZipFile(archive) as compressed:
                corrupt_member = compressed.testzip()
                if corrupt_member is not None:
                    raise RuntimeError(
                        f"Compressed package contains a corrupt entry: {corrupt_member}"
                    )
            os.replace(archive, target)
        except Exception as exc:
            temporary_archive.unlink(missing_ok=True)
            raise RuntimeError(f"Deployment package compression failed: {exc}") from exc
        self.logger.info(f"Compressed package to: {target}")
        return str(target)

    def _validate_manifest(self, package_path: Path) -> list[str]:
        manifest_path = package_path / _PACKAGE_MANIFEST_FILENAME
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return [f"Invalid package manifest: {exc}"]
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("algorithm") != "sha256"
            or not isinstance(payload.get("files"), dict)
        ):
            return ["Invalid package manifest schema"]

        failures: list[str] = []
        expected_files: set[str] = set()
        root_resolved = package_path.resolve()
        for relative_text, metadata in payload["files"].items():
            if not isinstance(relative_text, str) or not isinstance(metadata, dict):
                failures.append("Invalid package manifest entry")
                continue
            relative = PurePosixPath(relative_text)
            if (
                relative.is_absolute()
                or not relative.parts
                or any(part in {"", ".", ".."} for part in relative.parts)
                or ":" in relative.parts[0]
            ):
                failures.append(f"Unsafe package manifest path: {relative_text}")
                continue
            expected_files.add(relative.as_posix())
            target = package_path.joinpath(*relative.parts)
            try:
                target.resolve(strict=True).relative_to(root_resolved)
            except (FileNotFoundError, OSError, ValueError):
                failures.append(f"Manifest file is missing or unsafe: {relative_text}")
                continue
            if target.is_symlink() or not target.is_file():
                failures.append(f"Manifest entry is not a regular file: {relative_text}")
                continue
            expected_size = metadata.get("size")
            expected_hash = metadata.get("sha256")
            if (
                isinstance(expected_size, bool)
                or not isinstance(expected_size, int)
                or expected_size < 0
                or not isinstance(expected_hash, str)
                or len(expected_hash) != 64
            ):
                failures.append(f"Invalid manifest metadata: {relative_text}")
                continue
            if target.stat().st_size != expected_size:
                failures.append(f"Manifest size mismatch: {relative_text}")
                continue
            if self._sha256_file(target) != expected_hash.lower():
                failures.append(f"Manifest checksum mismatch: {relative_text}")

        actual_files = {
            path.relative_to(package_path).as_posix()
            for path in package_path.rglob("*")
            if path.is_file() and path.name != _PACKAGE_MANIFEST_FILENAME
        }
        unmanaged = sorted(actual_files - expected_files)
        missing = sorted(expected_files - actual_files)
        failures.extend(f"Unmanaged package file: {path}" for path in unmanaged)
        failures.extend(f"Manifest file is missing: {path}" for path in missing)
        return failures

    def validate_package(
        self,
        package_path: str | os.PathLike[str],
        *,
        require_manifest: bool = False,
    ) -> dict:
        """Validate package structure, syntax, configuration, and integrity."""
        issues: list[str] = []
        critical: list[str] = []

        try:
            package_path = Path(package_path)
        except (TypeError, ValueError):
            return {
                "valid": False,
                "issues": issues,
                "critical_issues": ["Package path is invalid"],
            }

        if not package_path.exists():
            critical.append("Package path does not exist")
            return {
                "valid": False,
                "issues": issues,
                "critical_issues": critical,
            }
        if not package_path.is_dir():
            critical.append("Package path is not a directory")
            return {
                "valid": False,
                "issues": issues,
                "critical_issues": critical,
            }

        directories: dict[str, Path] = {}
        for name in ("models", "scripts", "configs"):
            child = package_path / name
            if not child.is_dir() or child.is_symlink():
                critical.append(f"Missing directory: {name}")
            else:
                directories[name] = child

        models_dir = directories.get("models")
        if models_dir is not None:
            model_files = [
                path
                for path in models_dir.rglob("*")
                if path.is_file() and not path.is_symlink()
            ]
            if not model_files or not any(path.stat().st_size > 0 for path in model_files):
                critical.append("No model artifacts found")
            if any(path.is_symlink() for path in models_dir.rglob("*")):
                critical.append("Model artifacts must not contain symbolic links")

        scripts_dir = directories.get("scripts")
        if scripts_dir is not None:
            for script_name in ("run_deployment.py", "verify_deployment.py"):
                script = scripts_dir / script_name
                if not script.is_file() or script.is_symlink():
                    critical.append(f"Missing script: {script_name}")
                    continue
                try:
                    compile(
                        script.read_text(encoding="utf-8"),
                        str(script),
                        "exec",
                    )
                except (OSError, UnicodeError, SyntaxError) as exc:
                    critical.append(f"Invalid script {script_name}: {exc}")

        configs_dir = directories.get("configs")
        if configs_dir is not None:
            config_path = configs_dir / "config.yaml"
            if not config_path.is_file() or config_path.is_symlink():
                critical.append("Missing config: config.yaml")
            else:
                try:
                    config_payload = yaml.safe_load(
                        config_path.read_text(encoding="utf-8")
                    )
                except (OSError, UnicodeError, yaml.YAMLError) as exc:
                    critical.append(f"Invalid config.yaml: {exc}")
                else:
                    deployment = (
                        config_payload.get("deployment")
                        if isinstance(config_payload, dict)
                        else None
                    )
                    inference = (
                        deployment.get("inference")
                        if isinstance(deployment, dict)
                        else None
                    )
                    if not isinstance(inference, dict):
                        critical.append(
                            "Invalid config.yaml: deployment.inference must be a mapping"
                        )

        manifest_path = package_path / _PACKAGE_MANIFEST_FILENAME
        if manifest_path.is_file() and not manifest_path.is_symlink():
            critical.extend(self._validate_manifest(package_path))
        elif require_manifest:
            critical.append(f"Missing package manifest: {_PACKAGE_MANIFEST_FILENAME}")
        else:
            issues.append(f"Package manifest is absent: {_PACKAGE_MANIFEST_FILENAME}")

        return {
            "valid": len(critical) == 0,
            "issues": issues,
            "critical_issues": critical,
        }

    def _report_validation_issues(self, result: dict):
        self.logger.warning("Package validation issues found:")
        for issue in result.get('issues', []):
            self.logger.warning(f" - {issue}")
        for issue in result.get('critical_issues', []):
            self.logger.error(f" - {issue}")

    def _create_install_script(self, package_path: str, script_dir: str):
        """
        创建全自动环境安装脚本，支持跨平台。
        """
        # 1. Linux/Jetson/RaspberryPi Shell Script
        sh_content = r'''#!/bin/bash
# YOLOv8 Edge Deployment Installer

# 颜色控制
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Starting YOLOv8 Edge Environment Installer ===${NC}"

# 检测 OS
OS_TYPE=$(uname -s)
echo -e "[OK] OS Detected: ${GREEN}$OS_TYPE${NC}"

# 寻找可用的 Python 命令 (>=3.8)
PYTHON_CMD=""
for cmd in python3 python python3.10 python3.9 python3.8; do
    if command -v $cmd &> /dev/null; then
        VERSION=$($cmd -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
        MAJOR=$(echo $VERSION | cut -d. -f1)
        MINOR=$(echo $VERSION | cut -d. -f2)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 8 ]; then
            PYTHON_CMD=$cmd
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo -e "${RED}❌ Error: Python >= 3.8 is required but not found in PATH.${NC}"
    exit 1
fi
echo -e "[OK] Python Command Selected: ${GREEN}$PYTHON_CMD${NC} (Version: $VERSION)"

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "Creating virtual environment 'venv'..."
    $PYTHON_CMD -m venv venv
    if [ $? -ne 0 ]; then
        echo -e "${RED}❌ Error: Failed to create virtual environment.${NC}"
        exit 1
    fi
fi
source venv/bin/activate
echo -e "[OK] Virtual environment activated."

# 提供国内清华源镜像选择以加速下载
PIP_INDEX_OPT=""
read -t 10 -p "Whether to use Tsinghua Mirror to speed up dependency installation? (y/n, default n): " USE_MIRROR
if [ "$USE_MIRROR" = "y" ] || [ "$USE_MIRROR" = "Y" ]; then
    echo "[OK] Tsinghua Mirror selected."
    PIP_INDEX_OPT="-i https://pypi.tuna.tsinghua.edu.cn/simple"
fi

# 先检测并安装特定版 PyTorch (避免被 requirements.txt 里的默认源二次拉取覆盖)
echo "Installing PyTorch & Torchvision..."
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}[OK] NVIDIA GPU Detected. Installing torch with CUDA 11.8 support...${NC}"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
else
    echo -e "${YELLOW}i No NVIDIA GPU found. Installing CPU-only torch...${NC}"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Error: Failed to install PyTorch.${NC}"
    exit 1
fi

# 安装基础依赖
echo "Installing base requirements..."
pip install --upgrade pip $PIP_INDEX_OPT
pip install -r requirements.txt $PIP_INDEX_OPT

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Error: Failed to install requirements.${NC}"
    exit 1
fi

echo -e "${GREEN}=== Installation Completed ===${NC}"
echo "To run, use: source venv/bin/activate && python scripts/run_deployment.py <source>"
'''
        with open((Path(package_path) / "install_env.sh"), "w", encoding="utf-8") as f:
            f.write(sh_content)
        
        # 2. Windows Batch Script
        bat_content = r'''@echo off
echo ===================================================
echo === Starting YOLOv8 Edge Environment Installer ===
echo ===================================================

:: 寻找可用的 Python 命令
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python not found in PATH! Please install Python >= 3.8.
    pause
    exit /b 1
)

:: 检查并创建虚拟环境
if not exist venv (
    echo Creating virtual environment 'venv'...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)
call venv\Scripts\activate
echo [OK] Virtual environment activated.

:: 提供国内清华源镜像选择
set /p USE_MIRROR="Whether to use Tsinghua Mirror to speed up dependency installation? (y/n, default n): "
set PIP_INDEX_OPT=
if /i "%USE_MIRROR%"=="y" (
    echo Tsinghua Mirror selected.
    set PIP_INDEX_OPT=-i https://pypi.tuna.tsinghua.edu.cn/simple
)

:: 自动检测 NVIDIA GPU 并选择性下载 CUDA 11.8 Whl
where nvidia-smi >nul 2>nul
if %errorlevel% equ 0 (
    echo [OK] NVIDIA GPU detected. Installing torch with CUDA 11.8 support...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
) else (
    echo [INFO] No NVIDIA GPU found. Installing CPU-only torch...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

if %errorlevel% neq 0 (
    echo [ERROR] Failed to install PyTorch!
    pause
    exit /b 1
)

:: 安装基础依赖
echo Installing base requirements...
python -m pip install --upgrade pip %PIP_INDEX_OPT%
pip install -r requirements.txt %PIP_INDEX_OPT%

if %errorlevel% neq 0 (
    echo [ERROR] Failed to install requirements!
    pause
    exit /b 1
)

echo ===================================================
echo === Installation Completed successfully! ===
echo ===================================================
echo To run, use: venv\Scripts\activate && python scripts\run_deployment.py ^<source^>
pause
'''
        with open((Path(package_path) / "install_env.bat"), "w", encoding="utf-8") as f:
            f.write(bat_content)

        self.logger.info("[OK] Created automated installation scripts (sh/bat)")

    def _get_deployment_script_template(self) -> str:
        return '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 Edge Deployment Runner
Model: {model_filename}
Format: {model_ext}
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

# Add package root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
package_dir = os.path.dirname(script_dir)


def ensure_package_path():
    if package_dir not in sys.path:
        sys.path.insert(0, package_dir)


def load_yolo():
    ensure_package_path()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print("Failed to import ultralytics: %s" % exc)
        print("Install dependencies with: pip install -r requirements.txt")
        return None
    return YOLO


def resolve_model_path():
    return Path(package_dir) / "models" / "{model_filename}"


def resolve_config_path():
    return Path(package_dir) / "configs" / "config.yaml"


def model_path_exists(model_path):
    path = Path(model_path)
    if "{model_ext}" == "dir":
        return path.is_dir()
    return path.is_file()


def load_inference_config():
    config_path = resolve_config_path()
    if not config_path.is_file():
        raise RuntimeError("Package config not found: %s" % config_path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream) or {{}}
    try:
        options = payload["deployment"]["inference"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("Package config is missing deployment.inference") from exc
    if not isinstance(options, dict):
        raise RuntimeError("deployment.inference must be a mapping")
    return options


def build_parser():
    parser = argparse.ArgumentParser(description="Run YOLO inference from an edge deployment package")
    parser.add_argument("source", nargs="?", help="Image, video, directory, URL, or camera index")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--verify-only", action="store_true", help=argparse.SUPPRESS)
    return parser


def configured_value(args, options, name):
    cli_value = getattr(args, name)
    if cli_value is not None:
        return cli_value
    if name not in options:
        raise RuntimeError("Package config is missing deployment.inference.%s" % name)
    return options[name]


def normalize_source(source):
    source_text = str(source).strip()
    return int(source_text) if source_text.isdigit() else source_text


{device_specific_params}


def load_model(YOLO, model_path):
{model_load_code}
    return model


def run_inference(model, source, args, options):
    max_frames = int(configured_value(args, options, "max_frames"))
    if max_frames < 0:
        raise ValueError("max_frames must be non-negative")
    save_output = configured_value(args, options, "save")
    show_output = configured_value(args, options, "show")
    if not isinstance(save_output, bool) or not isinstance(show_output, bool):
        raise ValueError("save and show must be boolean")
    predict_options = {{
        "source": normalize_source(source),
        "conf": float(configured_value(args, options, "conf")),
        "iou": float(configured_value(args, options, "iou")),
        "imgsz": int(configured_value(args, options, "imgsz")),
        "device": configured_value(args, options, "device"),
        "save": save_output,
        "show": show_output,
        "project": str(options["project"]),
        "name": str(options["run_name"]),
        "stream": True,
    }}
    if not 0 <= predict_options["conf"] <= 1 or not 0 <= predict_options["iou"] <= 1:
        raise ValueError("conf and iou must be between zero and one")
    if predict_options["imgsz"] <= 0:
        raise ValueError("imgsz must be positive")

    processed = 0
    result_stream = model.predict(**predict_options)
    try:
        for _result in result_stream:
            processed += 1
            if max_frames and processed >= max_frames:
                break
    finally:
        close_stream = getattr(result_stream, "close", None)
        if callable(close_stream):
            close_stream()
    print("Inference completed. Processed %d frame(s)." % processed)
    return processed


def main(argv=()):
    args = build_parser().parse_args(argv)
    print("Starting YOLOv8 Deployment...")
    try:
        options = load_inference_config()
    except Exception as exc:
        print("[ERROR] Failed to load inference config: %s" % exc)
        return 1
    model_path = str(resolve_model_path())
    if not model_path_exists(model_path):
        print("Model file not found: %s" % model_path)
        return 1
    source = args.source or str(options.get("source") or "").strip()
    if not source and not args.verify_only:
        print("[ERROR] No inference source configured. Pass an image, video, directory, URL, or camera index.")
        return 2

    YOLO = load_yolo()
    if YOLO is None:
        return 1

    model = load_model(YOLO, model_path)
    if model is None:
        return 1
    if args.verify_only:
        print("Model load verification succeeded.")
        return 0
    try:
        run_inference(model, source, args, options)
    except KeyboardInterrupt:
        print("Inference stopped by user.")
    except Exception as exc:
        print("[ERROR] Inference failed: %s" % exc)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
'''
