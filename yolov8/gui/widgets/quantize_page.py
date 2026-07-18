#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""量化页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.quantize_page_helpers import _QuantizeThread
from yolov8.gui.widgets.quantize_page_config import load_quantize_page_config
from yolov8.gui.widgets.quantize_page_sections import (
    install_quantize_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.runtime_paths import resolve_configured_path

logger = logging.getLogger(__name__)


class QuantizePage(QWidget):
    """提供经过产物验证的静态 INT8 与 FP16 模型量化。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        runtime_config = get_config_manager()
        self._page_config = load_quantize_page_config(runtime_config)
        self._model_dialog_initial_dir = str(
            resolve_configured_path(
                self._page_config.model_dialog_initial_dir,
                config=runtime_config,
            )
        )
        self._calibration_dialog_initial_dir = str(
            resolve_configured_path(
                self._page_config.calibration_dialog_initial_dir,
                config=runtime_config,
            )
        )
        self._thread: Optional[_QuantizeThread] = None
        self._model_path = ""
        self._out_path = ""
        self._cal_data_path = ""
        self._shutdown_timeout_ms = self._page_config.shutdown_timeout_ms
        self._build_ui()
        self._on_type_changed(self._type_combo.currentData())

    def _set_status(self, message: str, object_name: str = "MutedText") -> None:
        set_status_label(self._status_lbl, message, object_name)

    def _show_open_result_warning(self, message: str) -> None:
        self._set_status(message, STATUS_WARNING)
        ToastNotification.show_message(message, level="WARN")

    def _show_open_result_error(self, action_label: str, exc: Exception) -> None:
        logger.exception("[QuantizePage] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        self._set_status(message, STATUS_ERROR)
        ToastNotification.show_message(message, level="ERROR")

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            self._model_dialog_initial_dir,
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _on_choose(self) -> None:
        self._choose_model()

    def _on_choose_cal(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 INT8 校准数据集配置",
            self._calibration_dialog_initial_dir,
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._cal_data_path = path
            self._cal_lbl.setText(Path(path).name)

    def _resolve_default_model_path(self) -> bool:
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_model_path()
            )
            self._model_path = str(model_path)
            self._model_lbl.setText(Path(self._model_path).name)
            return True
        except Exception:
            ToastNotification.show_message(
                "请先选择模型权重文件。",
                level="WARN",
            )
            return False

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        if not self._model_path and not self._resolve_default_model_path():
            return

        self._progress.setValue(0)
        self._out_path = ""
        self._out_path_lbl.setText("-")
        self._size_lbl.setText("文件大小: -")
        self._btn_open.setEnabled(False)
        self._btn.setEnabled(False)
        self._btn.setText("量化中...")

        quant_type = self._type_combo.currentData() or self._type_combo.currentText()
        quant_name = self._type_combo.currentText()
        imgsz = int(self._imgsz_combo.currentText())

        self._thread = _QuantizeThread(
            self._model_path,
            quant_type,
            imgsz,
            calibration_data=self._cal_data_path or None,
            parent=self,
        )
        self._thread.progress_changed.connect(
            lambda progress, message: (
                self._progress.setValue(progress),
                self._status_lbl.setText(message),
            )
        )
        self._thread.result_ready.connect(self._on_result)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

        ToastNotification.show_message(
            f"{quant_name}已开始。",
            level="INFO",
        )

    def _on_result(self, path: str) -> None:
        self._out_path = path
        self._out_path_lbl.setText(path)
        try:
            size_mb = Path(path).stat().st_size / 1048576
            self._size_lbl.setText(f"文件大小: {size_mb:.2f} MB")
        except Exception:
            logger.debug("读取输出文件大小失败: %s", path, exc_info=True)
        self._btn_open.setEnabled(True)
        ToastNotification.show_message(
            f"量化完成: {Path(path).name}",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._status_lbl.setText(f"[错误] {msg[:80]}")
        ToastNotification.show_message(
            f"量化失败: {msg[:50]}",
            level="ERROR",
        )

    def _on_finished(self) -> None:
        self._btn.setEnabled(True)
        self._btn.setText("开始量化")

    def _on_open_dir(self) -> None:
        if not self._out_path:
            self._show_open_result_warning("暂无可打开的量化结果，请先完成一次模型量化。")
            return
        try:
            open_path(Path(self._out_path), select=True)
        except Exception as exc:
            self._show_open_result_error("打开量化结果目录", exc)

    def _on_type_changed(self, quant_type: str) -> None:
        calibration_enabled = quant_type == "int8"
        self._cal_lbl.setEnabled(calibration_enabled)
        self._btn_cal.setEnabled(calibration_enabled)
        if calibration_enabled:
            self._status_lbl.setText("准备执行静态 INT8 量化。")
        else:
            self._status_lbl.setText("准备执行 FP16 导出。")

    def closeEvent(self, event: QCloseEvent) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(self._shutdown_timeout_ms):
                self._set_status("正在结束当前量化任务，请稍候。", STATUS_WARNING)
                event.ignore()
                return
        event.accept()


install_quantize_page_sections(QuantizePage)


__all__ = ["QuantizePage", "_QuantizeThread"]
