#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide6 dialog for comparing source and exported model detections."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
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
    get_gui_float_default,
    get_gui_int_default,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AlignmentSettings:
    confidence_threshold: float
    match_iou_threshold: float
    perfect_iou_threshold: float
    perfect_box_mae_px: float
    perfect_match_ratio: float
    high_fidelity_iou_threshold: float
    high_fidelity_match_ratio: float


class _AlignThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        pt_path: str,
        engine_path: str,
        test_image: str,
        settings: _AlignmentSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pt_path = pt_path
        self.engine_path = engine_path
        self.test_image = test_image
        self.settings = settings

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        from yolov8.optimization.precision_aligner import (
            AlignmentCancelled,
            PrecisionAligner,
        )
        from yolov8.utils.model_manager import model_manager

        try:
            if self.isInterruptionRequested():
                raise AlignmentCancelled()
            self.log_msg.emit("=> 正在载入基准模型 (PT)...")
            pt_model = model_manager.get_model(self.pt_path)
            if self.isInterruptionRequested():
                raise AlignmentCancelled()

            self.log_msg.emit("=> 正在载入待测加速模型 (Engine/ONNX)...")
            engine_model = model_manager.get_model(self.engine_path)
            if self.isInterruptionRequested():
                raise AlignmentCancelled()

            aligner = PrecisionAligner(pt_model, engine_model)
            self.log_msg.emit(f"=> 开始执行检测框精度对齐: {self.test_image}")
            result = aligner.compare_on_image(
                self.test_image,
                confidence_threshold=self.settings.confidence_threshold,
                match_iou_threshold=self.settings.match_iou_threshold,
                perfect_iou_threshold=self.settings.perfect_iou_threshold,
                perfect_box_mae_px=self.settings.perfect_box_mae_px,
                perfect_match_ratio=self.settings.perfect_match_ratio,
                high_fidelity_iou_threshold=(
                    self.settings.high_fidelity_iou_threshold
                ),
                high_fidelity_match_ratio=(
                    self.settings.high_fidelity_match_ratio
                ),
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise AlignmentCancelled()
            self.result_ready.emit(result)
        except AlignmentCancelled:
            self.cancelled.emit()
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                logger.exception("精度对齐失败")
                self.error_occurred.emit(str(exc))


class PrecisionAlignDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.thread: _AlignThread | None = None
        self._browse_buttons: list[QPushButton] = []
        self.setWindowTitle("🎯 模型转换精度对齐验证")
        self.resize(620, 500)
        self._build_ui()

    @staticmethod
    def _settings() -> _AlignmentSettings:
        prefix = "precision_align_dialog"
        return _AlignmentSettings(
            confidence_threshold=get_gui_float_default(
                f"{prefix}.confidence_threshold"
            ),
            match_iou_threshold=get_gui_float_default(
                f"{prefix}.match_iou_threshold"
            ),
            perfect_iou_threshold=get_gui_float_default(
                f"{prefix}.perfect_iou_threshold"
            ),
            perfect_box_mae_px=get_gui_float_default(
                f"{prefix}.perfect_box_mae_px"
            ),
            perfect_match_ratio=get_gui_float_default(
                f"{prefix}.perfect_match_ratio"
            ),
            high_fidelity_iou_threshold=get_gui_float_default(
                f"{prefix}.high_fidelity_iou_threshold"
            ),
            high_fidelity_match_ratio=get_gui_float_default(
                f"{prefix}.high_fidelity_match_ratio"
            ),
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.pt_edit = self._add_row(
            root,
            "原始权重 (FP32 .pt):",
            "选择原始权重",
            "PyTorch 权重 (*.pt)",
        )
        self.eg_edit = self._add_row(
            root,
            "转换后权重:",
            "选择转换后权重",
            "导出模型 (*.engine *.onnx *.pt)",
        )
        self.img_edit = self._add_row(
            root,
            "测试参考图像:",
            "选择测试图像",
            "图像 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("CodeDisplay")
        root.addWidget(self.log_txt, 1)

        button_row = QHBoxLayout()
        button_row.addStretch()
        self.close_button = QPushButton("关闭")
        self.close_button.setObjectName("BtnSecondary")
        self.close_button.clicked.connect(self.reject)
        apply_action_button_metrics(self.close_button)
        button_row.addWidget(self.close_button)

        self.cancel_button = QPushButton("取消对齐")
        self.cancel_button.setObjectName("BtnWarning")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        apply_action_button_metrics(self.cancel_button)
        button_row.addWidget(self.cancel_button)

        self.btn_run = QPushButton("执行跨平台一致性测试")
        self.btn_run.setObjectName("BtnPrimary")
        apply_action_button_metrics(self.btn_run)
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self._run)
        button_row.addWidget(self.btn_run)
        root.addLayout(button_row)

    def _add_row(
        self,
        layout: QVBoxLayout,
        text: str,
        dialog_title: str,
        file_filter: str,
    ) -> QLineEdit:
        row = QHBoxLayout()
        label = QLabel(text)
        label.setObjectName("FormLabel")
        row.addWidget(label)
        edit = QLineEdit()
        row.addWidget(edit, 1)
        button = QPushButton("浏览")
        button.setObjectName("BtnSecondary")
        apply_action_button_metrics(button, fixed_width=64)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(
            lambda: self._browse_into(edit, dialog_title, file_filter)
        )
        self._browse_buttons.append(button)
        row.addWidget(button)
        layout.addLayout(row)
        return edit

    def _browse_into(
        self,
        edit: QLineEdit,
        dialog_title: str,
        file_filter: str,
    ) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            dialog_title,
            edit.text(),
            file_filter,
        )
        if path:
            edit.setText(path)

    def _run(self) -> None:
        if thread_is_running(self.thread):
            return
        paths = [
            self.pt_edit.text().strip(),
            self.eg_edit.text().strip(),
            self.img_edit.text().strip(),
        ]
        if not all(paths):
            QMessageBox.warning(
                self,
                "信息缺失",
                "必须同时提供基准模型、待测模型和参考图像。",
            )
            return
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            QMessageBox.warning(self, "文件不存在", f"请检查文件: {missing[0]}")
            return

        self.log_txt.clear()
        self.thread = _AlignThread(
            paths[0],
            paths[1],
            paths[2],
            self._settings(),
            parent=self,
        )
        self.thread.log_msg.connect(self._append_log)
        self.thread.result_ready.connect(self._on_result)
        self.thread.error_occurred.connect(self._on_error)
        self.thread.cancelled.connect(self._on_cancelled)
        self.thread.finished.connect(self._on_thread_finished)
        self._set_running_state(True)
        self.thread.start()

    def _cancel(self) -> None:
        if not thread_is_running(self.thread):
            return
        request_thread_stop(self.thread)
        self.cancel_button.setEnabled(False)
        self._append_log("正在等待当前模型推理结束…")

    def _on_result(self, result: dict) -> None:
        try:
            self._append_log("=" * 45)
            self._append_log(
                f"精度对齐结论: {result.get('alignment_status', '未知')}"
            )
            self._append_log(
                "  匹配检测框: "
                f"{int(result.get('matched_count', 0))} / "
                f"PT {int(result.get('pt_total', 0))}, "
                f"导出模型 {int(result.get('engine_total', 0))}"
            )
            self._append_log(
                f"  匹配覆盖率: {float(result.get('match_ratio', 0)):.2%}"
            )
            self._append_log(
                "  框中心距离偏离均值 (MAE): "
                f"{float(result.get('mean_box_mae_px', 0)):.3f} px"
            )
            self._append_log(
                "  置信度数值偏离均值: "
                f"{float(result.get('mean_conf_mae', 0)):.4f}"
            )
            self._append_log(
                f"  平均重合度 (Mean IoU): {float(result.get('mean_iou', 0)):.4f}"
            )
            self._append_log(
                f"  加速倍率: {float(result.get('speedup_ratio', 0)):.2f}x"
            )
            self._append_log("=" * 45)
        except (TypeError, ValueError, OverflowError) as exc:
            self._on_error(f"无法展示对齐结果: {exc}")

    def _on_error(self, message: str) -> None:
        self._append_log(f"[错误] 对齐失败: {message}")

    def _on_cancelled(self) -> None:
        self._append_log("精度对齐已取消。")

    def _on_thread_finished(self) -> None:
        thread = self.thread
        self.thread = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_run.setText("对齐中..." if running else "执行跨平台一致性测试")
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(True)
        for control in (
            self.pt_edit,
            self.eg_edit,
            self.img_edit,
            *self._browse_buttons,
        ):
            control.setEnabled(not running)

    def _append_log(self, text: str) -> None:
        append_plain_text(self.log_txt, str(text))

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.thread
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "precision_align_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.thread is thread:
            self.thread = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("对齐任务仍在停止，请稍后再次关闭。")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("对齐任务仍在停止，请稍后再次关闭。")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["PrecisionAlignDialog"]
