#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""量化页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.quantize_page_helpers import _QuantizeThread
from yolov8.gui.widgets.quantize_page_sections import (
    install_quantize_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class QuantizePage(QWidget):
    """支持动态量化、INT8、FP16 与混合精度的模型量化页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_QuantizeThread] = None
        self._model_path = ""
        self._out_path = ""
        self._cal_data_path = ""
        self._threshold = 0.7
        self._build_ui()

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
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
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._cal_data_path = path
            self._cal_lbl.setText(Path(path).name)

    def _resolve_default_model_path(self) -> bool:
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_model_path("yolov8/weights/yolov8n.pt")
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
            threshold=self._threshold,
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
        self._thread.hybrid_metrics.connect(self._on_hybrid_metrics)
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
        if self._out_path:
            open_path(Path(self._out_path), select=True)

    def _on_type_changed(self, quant_type: str) -> None:
        if quant_type == "hybrid":
            self._threshold = 0.7
            self._status_lbl.setText(
                "混合模式：敏感度阈值 = 0.7。"
                "敏感层保留 FP16，其他层使用 INT8。"
            )
        else:
            self._status_lbl.setText("准备开始量化。")

    def _on_hybrid_metrics(self, metrics: dict) -> None:
        fp16_layers = metrics.get("fp16_layers", 0)
        int8_layers = metrics.get("int8_layers", 0)
        total_layers = metrics.get("total_layers", fp16_layers + int8_layers)
        expected_speedup = metrics.get("expected_speedup", 0.0)
        precision_loss = metrics.get("precision_loss", 0.0)

        self._size_lbl.setText(
            "FP16 层: "
            f"{fp16_layers} | INT8 层: {int8_layers} | 总层数: {total_layers} | "
            f"预计加速: {expected_speedup:.1f}x | "
            f"精度损失: {precision_loss * 100:.2f}%"
        )
        ToastNotification.show_message(
            f"混合量化已就绪: FP16={fp16_layers}, "
            f"INT8={int8_layers}, 预计加速 {expected_speedup:.1f}x。",
            level="OK",
        )


install_quantize_page_sections(QuantizePage)


__all__ = ["QuantizePage", "_QuantizeThread"]
