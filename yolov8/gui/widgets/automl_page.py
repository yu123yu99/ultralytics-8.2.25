#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AutoML 超参数搜索页面。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.automl_page_helpers import _AutoMLThread, _STRATEGY_HINTS
from yolov8.gui.widgets.automl_page_sections import install_automl_page_sections
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


def _automl_page_default_int(key: str) -> int:
    return get_gui_int_default(f"automl_page.{key}")


def _automl_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _automl_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _show_automl_toast(message: str, level: str, duration_name: str) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_automl_page_default_int(f"toast_{duration_name}_duration_ms"),
    )


class AutoMLPage(QWidget):
    """用于超参数搜索与最优配置回写的页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_AutoMLThread] = None
        self._model_path = ""
        self._data_path = ""
        self._best_params: dict = {}
        self._build_ui()
        self._on_strategy_changed(self._strategy_combo.currentData())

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

    def _choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集配置",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_path = path
            self._data_lbl.setText(Path(path).name)

    def _on_strategy_changed(self, strategy: Optional[str]) -> None:
        self._strategy_hint.setText(_STRATEGY_HINTS.get(strategy or "", ""))

    def _on_start(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        model_path = self._model_path
        if not model_path:
            try:
                from yolov8.utils.common.path import get_path_helper

                model_path = str(
                    get_path_helper()._resolve_path(
                        self._config.get_training_model_path()
                    )
                )
                self._model_lbl.setText(Path(model_path).name)
            except Exception:
                _show_automl_toast(
                    "请先选择模型权重文件。",
                    "WARN",
                    "warning",
                )
                return

        if not self._data_path:
            _show_automl_toast(
                "请先选择数据集 YAML 文件。",
                "WARN",
                "warning",
            )
            return

        self._log_edit.clear()
        self._best_text.clear()
        self._best_params = {}
        self._btn_apply.setEnabled(False)
        self._btn_run.setEnabled(False)
        self._btn_run.setText("搜索中...")

        self._thread = _AutoMLThread(
            model_path=model_path,
            data_config=self._data_path,
            strategy=self._strategy_combo.currentData() or self._strategy_combo.currentText(),
            max_trials=self._trials_spin.value(),
            epochs_per_trial=self._epochs_spin.value(),
            parent=self,
        )
        self._thread.trial_done.connect(self._on_trial)
        self._thread.search_done.connect(self._on_done)
        self._thread.log_line.connect(self._on_log)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        _show_automl_toast(
            "AutoML 搜索已在后台启动。",
            "INFO",
            "start",
        )

    def _on_trial(self, trial: int, score: float, params: dict) -> None:
        self._append_log_line(f"试验 {trial} 得分={score:.4f} 参数={params}")

    def _on_log(self, line: str) -> None:
        self._append_log_line(line)

    def _append_log_line(self, line: str) -> None:
        append_plain_text(self._log_edit, line)

    def _on_done(self, best: dict) -> None:
        self._best_params = best
        if best:
            self._best_text.setPlainText(
                json.dumps(best, indent=2, ensure_ascii=False)
            )
            self._btn_apply.setEnabled(True)
            _show_automl_toast(
                f"AutoML 搜索完成 | 最佳得分={best.get('best_score', '?')}",
                "OK",
                "success",
            )
        else:
            self._best_text.setPlainText("未生成最优参数。")

    def _on_error(self, msg: str) -> None:
        self._append_log_line(f"[错误] {msg}")
        _show_automl_toast(
            f"AutoML 搜索失败: {_automl_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_finished(self) -> None:
        self._btn_run.setEnabled(True)
        self._btn_run.setText("开始搜索")
        self._thread = None

    def _on_apply(self) -> None:
        try:
            from yolov8.optimization.automl import AutoMLTuner

            tuner = AutoMLTuner(cfg=None, model_path="", data_config="")
            tuner.best_params = self._best_params
            config_path = str(self._config.config_path)
            if tuner.apply_best_params_to_config(config_path):
                _show_automl_toast(
                    "最优参数已写回 config.yaml。",
                    "OK",
                    "success",
                )
            else:
                _show_automl_toast(
                    "写回失败，请检查目标路径。",
                    "ERROR",
                    "error",
                )
        except Exception as exc:
            _show_automl_toast(
                f"写回失败: {_automl_page_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
                "error",
            )


install_automl_page_sections(AutoMLPage)


__all__ = ["AutoMLPage"]
