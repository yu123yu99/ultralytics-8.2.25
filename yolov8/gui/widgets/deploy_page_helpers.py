#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeployPage 的辅助线程。"""
from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


def _config_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _positive_float_or_none(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _verification_timeout_sec(config):
    timeout = _positive_float_or_none(
        config.get("deployment.verify_process_timeout_sec", None)
    )
    if timeout is not None:
        return timeout
    return _positive_float_or_none(
        config.get("deployment.verify_runner_timeout_sec", None)
    )


def _verification_package_root(package_path: str) -> Path:
    package = Path(package_path)
    if package.is_dir():
        return package
    if package.is_file() and package.suffix.lower() == ".zip":
        expanded_dir = package.with_suffix("")
        if expanded_dir.is_dir():
            return expanded_dir
    return package


def _verification_checks(output: str) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    for line in str(output or "").splitlines():
        text = line.strip()
        if not text:
            continue
        level = "info"
        if text.startswith("[OK]"):
            level = "ok"
        elif text.startswith("[ERROR]"):
            level = "error"
        elif text.startswith("[WARN]"):
            level = "warn"
        elif text.lower().startswith("install with:"):
            level = "fix"
        checks.append({"level": level, "message": text})
    return checks


def _verification_summary(status: str, output: str, exit_code=None) -> str:
    checks = _verification_checks(output)
    first_error = next(
        (item["message"] for item in checks if item["level"] == "error"),
        "",
    )
    if status == "success":
        return "Deployment package verification passed"
    if status == "timeout":
        return "Deployment package verification timed out"
    if first_error:
        return first_error
    if exit_code is not None:
        return f"Deployment package verification failed with exit code {exit_code}"
    return "Deployment package verification failed"


def run_package_verification(package_path: str, config) -> dict:
    package_root = _verification_package_root(package_path)
    script = package_root / "scripts" / "verify_deployment.py"
    if not script.is_file():
        output = f"[ERROR] Verification script not found: {script}"
        return {
            "status": "failed",
            "exit_code": None,
            "package_path": str(package_path),
            "package_root": str(package_root),
            "script": str(script),
            "output": output,
            "checks": _verification_checks(output),
            "summary": _verification_summary("failed", output),
        }

    timeout = _verification_timeout_sec(config)
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(package_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        output = str(output)
        if output:
            output = output.rstrip() + "\n"
        output += f"[ERROR] Verification process timed out after {timeout} seconds"
        return {
            "status": "timeout",
            "exit_code": None,
            "package_path": str(package_path),
            "package_root": str(package_root),
            "script": str(script),
            "output": output,
            "checks": _verification_checks(output),
            "summary": _verification_summary("timeout", output),
        }

    output = result.stdout or ""
    status = "success" if result.returncode == 0 else "failed"
    return {
        "status": status,
        "exit_code": result.returncode,
        "package_path": str(package_path),
        "package_root": str(package_root),
        "script": str(script),
        "output": output,
        "checks": _verification_checks(output),
        "summary": _verification_summary(status, output, result.returncode),
    }


class _DeployThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(str, float)
    verification_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        platform: str,
        use_onnx: bool,
        use_trt: bool,
        use_fp16: bool,
        run_benchmark: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._platform = platform
        self._use_onnx = use_onnx
        self._use_trt = use_trt
        self._use_fp16 = use_fp16
        self._run_benchmark = run_benchmark

    def run(self) -> None:
        attached_loggers = []
        handler = None
        try:
            import logging as _logging

            class _Handler(_logging.Handler):
                def __init__(self, sig) -> None:
                    super().__init__()
                    self._sig = sig

                def emit(self, record: _logging.LogRecord) -> None:
                    try:
                        self._sig.emit(self.format(record))
                    except Exception:
                        pass

            handler = _Handler(self.log_line)
            handler.setFormatter(_logging.Formatter("%(levelname)s | %(message)s"))
            for logger_name in (
                "yolov8.deployment.deployer",
                "yolov8.optimization.optimizer",
            ):
                log = _logging.getLogger(logger_name)
                log.addHandler(handler)
                log.setLevel(_logging.INFO)
                attached_loggers.append(log)

            from yolov8.config.config_utils import GUIConfigManager
            from yolov8.deployment.deployer import UnifiedEdgeDeployer

            cfg = GUIConfigManager()
            cfg.set("deployment.target_platform", self._platform)
            cfg.set("deployment.optimization.onnx", self._use_onnx)
            cfg.set("deployment.optimization.tensorrt", self._use_trt)
            cfg.set("deployment.optimization.fp16", self._use_fp16)
            cfg.save()

            deployer = UnifiedEdgeDeployer(auto_detect=False, validate_config=False)
            self.log_line.emit(f"部署目标平台: {self._platform}")

            result = deployer.deploy(
                model_path=self._model_path if self._model_path else None,
                run_benchmark=self._run_benchmark,
            )
            package_path = result.get("artifact_path", "")
            size_mb = result.get("size_mb", 0.0)

            if result.get("status") == "success":
                self.finished_ok.emit(str(package_path), float(size_mb))
                if _config_bool(cfg.get("deployment.validate_after_deploy", None), False):
                    self.log_line.emit("Running deployment package verification...")
                    self.verification_ready.emit(
                        run_package_verification(str(package_path), cfg)
                    )
            else:
                self.error_occurred.emit(str(result.get("error") or "部署打包失败，请查看日志。"))
        except Exception as exc:
            logger.error("Deploy thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            if handler is not None:
                for log in attached_loggers:
                    try:
                        log.removeHandler(handler)
                    except Exception:
                        pass


class _TRTTuneThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        test_image: str,
        precisions: list[str],
        num_runs: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._test_image = test_image
        self._precisions = precisions
        self._num_runs = num_runs

    def run(self) -> None:
        try:
            from yolov8.core.tensorrt_tuner import TensorRTTuner

            self.log_line.emit("[TRT 调优] 正在初始化调优器...")
            tuner = TensorRTTuner(self._model_path)
            best = tuner.auto_tune(
                test_image=self._test_image,
                precisions=self._precisions,
                num_runs=self._num_runs,
            )
            if best:
                self.log_line.emit(
                    f"[TRT 调优] 最佳配置: {best['precision']} -> "
                    f"{best.get('fps', 0):.1f} FPS, "
                    f"延迟 {best.get('avg_latency_ms', 0):.2f} ms"
                )
                self.finished_ok.emit(best)
            else:
                self.error_occurred.emit("未生成有效的 TensorRT 配置，请检查 TensorRT 环境。")
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class _MidasExportThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal()
    error_occurred = Signal(str)
    progress_update = Signal(int)

    def run(self) -> None:
        try:
            import torch

            from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

            def _progress(message: str, percent: int) -> None:
                self.log_line.emit(f"[MiDaS 导出] {message}")
                self.progress_update.emit(percent)

            exporter = DepthModelExporter(progress_cb=_progress)
            _progress("正在加载 MiDaS PyTorch 权重...", 5)

            model = (
                torch.hub.load(
                    "intel-isl/MiDaS",
                    "MiDaS_small",
                    pretrained=True,
                    trust_repo=True,
                )
                .cpu()
                .eval()
            )

            _progress("正在导出 ONNX...", 20)
            onnx_path = exporter.export_onnx(model, input_size=(384, 384))

            _progress("正在构建 TensorRT 引擎...", 60)
            engine_path = exporter.export_tensorrt(onnx_path)

            if engine_path:
                _progress("TensorRT 导出完成。", 100)
            else:
                _progress("ONNX 导出完成，将使用 ONNX Runtime 兜底。", 100)

            self.finished_ok.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class _FieldPackageThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, model_path: str, parent=None) -> None:
        super().__init__(parent)
        self._model_path = model_path

    def run(self) -> None:
        try:
            from yolov8.utils.ops_feature_hub import create_field_delivery_package

            self.log_line.emit("正在生成现场交付包：复制模型、配置、自检报告和启动脚本...")
            package = create_field_delivery_package(self._model_path)
            self.log_line.emit(f"现场交付包目录: {package.package_dir}")
            if package.zip_path:
                self.log_line.emit(f"现场交付包压缩文件: {package.zip_path}")
            self.finished_ok.emit(package)
        except Exception as exc:
            logger.error("Field package thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = ["_DeployThread", "_FieldPackageThread", "_MidasExportThread", "_TRTTuneThread"]
