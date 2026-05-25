#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪枝页面。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.prune_page_helpers import _PruneThread
from yolov8.gui.widgets.prune_page_sections import install_prune_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification


class PrunePage(QWidget):
    """支持结构化与非结构化剪枝的模型剪枝页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_PruneThread] = None
        self._model_path = ""
        self._out_path = ""
        self._build_ui()

    def _on_choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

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

        for label in self._metrics.values():
            label.setText("-")

        self._out_path = ""
        self._btn_open.setEnabled(False)
        self._progress.setValue(0)
        self._btn_run.setEnabled(False)
        self._btn_run.setText("剪枝中...")

        self._thread = _PruneThread(
            model_path=self._model_path,
            ratio=self._ratio_spin.value(),
            prune_type=self._type_combo.currentData() or self._type_combo.currentText(),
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

        ToastNotification.show_message("模型剪枝已开始。", level="INFO")

    def _on_result(self, result: dict) -> None:
        self._metrics["original_size_mb"].setText(
            f"{result.get('original_size_mb', 0):.2f}"
        )
        self._metrics["pruned_size_mb"].setText(
            f"{result.get('pruned_size_mb', 0):.2f}"
        )
        self._metrics["compression_ratio"].setText(
            f"{result.get('compression_ratio', 0):.1f}"
        )
        self._out_path = result.get("pruned_model_path", "")
        self._btn_open.setEnabled(bool(self._out_path))
        ToastNotification.show_message(
            f"剪枝完成，压缩率: {result.get('compression_ratio', 0):.1f}%",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._status_lbl.setText(f"[错误] {msg[:80]}")
        ToastNotification.show_message(
            f"剪枝失败: {msg[:50]}",
            level="ERROR",
        )

    def _on_finished(self) -> None:
        self._btn_run.setEnabled(True)
        self._btn_run.setText("开始剪枝")

    def _on_open_dir(self) -> None:
        if self._out_path:
            open_path(Path(self._out_path), select=True)


install_prune_page_sections(PrunePage)


__all__ = ["PrunePage", "_PruneThread"]
