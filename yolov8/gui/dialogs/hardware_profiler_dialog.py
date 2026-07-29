#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide6 dialog for destructive hardware capacity profiling."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread,
    thread_is_running,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)

logger = logging.getLogger(__name__)


def _profile_default_int(key: str) -> int:
    return get_gui_int_default(f"hardware_profiler_dialog.{key}")


class _ProfileThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict, dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        model_path: str,
        imgsz: int,
        device: str,
        start_batch: int,
        max_batch_limit: int,
        growth_factor: float,
        latency_iterations: int,
        latency_warmup_iterations: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.imgsz = imgsz
        self.device = device
        self.start_batch = start_batch
        self.max_batch_limit = max_batch_limit
        self.growth_factor = growth_factor
        self.latency_iterations = latency_iterations
        self.latency_warmup_iterations = latency_warmup_iterations

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        from yolov8.optimization.hardware_profiler import (
            HardwareProfiler,
            ProfilingCancelled,
        )

        try:
            profiler = HardwareProfiler(self.model_path, device=self.device)
            self.log_msg.emit("=> 阶段1：动态探测最大安全 Batch Size...")
            batch_result = profiler.profile_max_batch_size(
                imgsz=self.imgsz,
                start_batch=self.start_batch,
                max_limit=self.max_batch_limit,
                growth_factor=self.growth_factor,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise ProfilingCancelled()

            self.log_msg.emit("=> 阶段2：端到端延迟分布分析...")
            latency_result = profiler.profile_latency_breakdown(
                imgsz=self.imgsz,
                num_iters=self.latency_iterations,
                warmup_iters=self.latency_warmup_iterations,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise ProfilingCancelled()
            self.result_ready.emit(batch_result, latency_result)
        except ProfilingCancelled:
            self.cancelled.emit()
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                logger.exception("硬件性能分析失败")
                self.error_occurred.emit(str(exc))


class HardwareProfilerDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.t: _ProfileThread | None = None
        self.setWindowTitle("⚡ 硬件极限性能压测器")
        self.resize(620, 520)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("目标模型:"))
        self.model_edit = QLineEdit()
        model_row.addWidget(self.model_edit, 1)
        self.model_button = QPushButton("浏览")
        self.model_button.setObjectName("BtnSecondary")
        self.model_button.clicked.connect(self._browse_model)
        apply_action_button_metrics(self.model_button)
        model_row.addWidget(self.model_button)
        root.addLayout(model_row)

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("输入尺寸:"))
        self.imgsz_spn = QSpinBox()
        self.imgsz_spn.setRange(
            _profile_default_int("image_size_min"),
            _profile_default_int("image_size_max"),
        )
        self.imgsz_spn.setValue(_profile_default_int("default_image_size"))
        self.imgsz_spn.setSingleStep(_profile_default_int("image_size_step"))
        settings_row.addWidget(self.imgsz_spn)

        settings_row.addWidget(QLabel("目标设备:"))
        self.device_combo = QComboBox()
        self._populate_devices()
        settings_row.addWidget(self.device_combo, 1)
        root.addLayout(settings_row)

        warning = QLabel(
            "压测会逐步提高批量并可能触发内存不足保护，"
            "运行期间请暂停其他模型任务。"
        )
        warning.setWordWrap(True)
        warning.setObjectName("MutedText")
        root.addWidget(warning)

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("IngestLogDisplay")
        root.addWidget(self.log_txt, 1)

        button_row = QHBoxLayout()
        button_row.addStretch()
        self.close_button = QPushButton("关闭")
        self.close_button.setObjectName("BtnSecondary")
        self.close_button.clicked.connect(self.reject)
        apply_action_button_metrics(self.close_button)
        button_row.addWidget(self.close_button)

        self.cancel_button = QPushButton("取消压测")
        self.cancel_button.setObjectName("BtnWarning")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._on_cancel)
        apply_action_button_metrics(self.cancel_button)
        button_row.addWidget(self.cancel_button)

        self.btn_run = QPushButton("启动深层压测")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.clicked.connect(self._on_run)
        apply_action_button_metrics(self.btn_run)
        button_row.addWidget(self.btn_run)
        root.addLayout(button_row)

    def _populate_devices(self) -> None:
        self.device_combo.clear()
        self.device_combo.addItem("自动选择", "auto")
        self.device_combo.addItem("CPU", "cpu")
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(index)
                except Exception:
                    name = f"CUDA {index}"
                self.device_combo.addItem(f"CUDA:{index} - {name}", f"cuda:{index}")

        default_device = str(
            get_gui_default("hardware_profiler_dialog.default_device")
        )
        selected = self.device_combo.findData(default_device)
        self.device_combo.setCurrentIndex(selected if selected >= 0 else 0)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型",
            "",
            "模型文件 (*.pt *.onnx *.engine)",
        )
        if path:
            self.model_edit.setText(path)

    def _selected_max_batch_limit(self, device: str) -> int:
        is_cpu = device == "cpu" or (
            device == "auto" and not torch.cuda.is_available()
        )
        key = "cpu_max_batch_limit" if is_cpu else "gpu_max_batch_limit"
        return _profile_default_int(key)

    def _on_run(self) -> None:
        if thread_is_running(self.t):
            return
        model_path = self.model_edit.text().strip()
        if not model_path:
            QMessageBox.warning(self, "缺少模型", "请选择要压测的模型文件。")
            return
        if not Path(model_path).is_file():
            QMessageBox.warning(self, "模型不存在", "请选择有效的模型文件。")
            return

        device = str(self.device_combo.currentData() or "auto")
        self.log_txt.clear()
        self._append_log("即将执行内存上限和延迟分析...")
        self.t = _ProfileThread(
            model_path=model_path,
            imgsz=self.imgsz_spn.value(),
            device=device,
            start_batch=_profile_default_int("start_batch"),
            max_batch_limit=self._selected_max_batch_limit(device),
            growth_factor=get_gui_float_default(
                "hardware_profiler_dialog.batch_growth_factor"
            ),
            latency_iterations=_profile_default_int("latency_iterations"),
            latency_warmup_iterations=_profile_default_int(
                "latency_warmup_iterations"
            ),
            parent=self,
        )
        self.t.log_msg.connect(self._append_log)
        self.t.error_occurred.connect(self._on_error)
        self.t.cancelled.connect(self._on_cancelled)
        self.t.result_ready.connect(self._on_result)
        self.t.finished.connect(self._on_thread_finished)
        self._set_running_state(True)
        self.t.start()

    def _on_cancel(self) -> None:
        if not thread_is_running(self.t):
            return
        request_thread_stop(self.t)
        self.cancel_button.setEnabled(False)
        self._append_log("正在等待当前推理步骤结束…")

    def _on_result(self, batch_result: dict, latency_result: dict) -> None:
        self._append_log("=" * 40)
        self._append_log("压测报告完成：")
        self._append_log(
            "  [安全边界] 最大并发 Batch Size: "
            f"{batch_result.get('max_safe_batch_size', '未知')}"
        )
        self._append_log(
            "  [流水线耗时] 前处理: "
            f"{float(latency_result.get('avg_preprocess_ms', 0)):.2f} ms"
        )
        self._append_log(
            "  [流水线耗时] 网络推理: "
            f"{float(latency_result.get('avg_inference_ms', 0)):.2f} ms"
        )
        self._append_log(
            "  [流水线耗时] 后处理: "
            f"{float(latency_result.get('avg_postprocess_ms', 0)):.2f} ms"
        )
        self._append_log(
            "  [理论值] 端到端 FPS: "
            f"{float(latency_result.get('simulated_fps', 0)):.1f}"
        )
        self._append_log("=" * 40)

    def _on_error(self, message: str) -> None:
        self._append_log(f"[压测中断] {message}")

    def _on_cancelled(self) -> None:
        self._append_log("硬件性能分析已取消。")

    def _on_thread_finished(self) -> None:
        thread = self.t
        self.t = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_run.setText("压测中..." if running else "启动深层压测")
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(True)
        self.model_edit.setEnabled(not running)
        self.model_button.setEnabled(not running)
        self.imgsz_spn.setEnabled(not running)
        self.device_combo.setEnabled(not running)

    def _append_log(self, text: str) -> None:
        append_plain_text(self.log_txt, str(text))

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.t
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = _profile_default_int(
                "background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.t is thread:
            self.t = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("性能分析仍在停止，请稍后再次关闭。")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("性能分析仍在停止，请稍后再次关闭。")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["HardwareProfilerDialog"]
