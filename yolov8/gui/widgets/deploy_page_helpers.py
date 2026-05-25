#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeployPage 的辅助线程。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class _DeployThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(str, float)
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
                model_path=self._model_path if self._model_path else None
            )
            package_path = result.get("artifact_path", "")
            size_mb = result.get("size_mb", 0.0)

            if result.get("status") == "success":
                self.finished_ok.emit(str(package_path), float(size_mb))
            else:
                self.error_occurred.emit("部署打包失败，请查看日志。")
        except Exception as exc:
            logger.error("Deploy thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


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
                self.error_occurred.emit(
                    "未生成有效的 TensorRT 配置，请检查 TensorRT 环境。"
                )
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

            model = torch.hub.load(
                "intel-isl/MiDaS",
                "MiDaS_small",
                pretrained=True,
                trust_repo=True,
            ).cpu().eval()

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
