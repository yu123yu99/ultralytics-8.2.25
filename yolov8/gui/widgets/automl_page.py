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
from yolov8.gui.widgets.automl_page_helpers import _AutoMLThread, _STRATEGY_HINTS
from yolov8.gui.widgets.automl_page_sections import install_automl_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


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
                        self._config.get_training_model_path(
                            "yolov8/weights/yolov8n.pt"
                        )
                    )
                )
                self._model_lbl.setText(Path(model_path).name)
            except Exception:
                ToastNotification.show_message(
                    "请先选择模型权重文件。",
                    level="WARN",
                )
                return

        if not self._data_path:
            ToastNotification.show_message(
                "请先选择数据集 YAML 文件。",
                level="WARN",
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
        ToastNotification.show_message(
            "AutoML 搜索已在后台启动。",
            level="INFO",
        )

    def _on_trial(self, trial: int, score: float, params: dict) -> None:
        self._log_edit.append(
            f"<span style='color:#00E5FF'>试验 {trial}</span> "
            f"得分={score:.4f} 参数={params}"
        )

    def _on_log(self, line: str) -> None:
        self._log_edit.append(f"<span style='color:#4B5563'>{line}</span>")
        scrollbar = self._log_edit.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_done(self, best: dict) -> None:
        self._best_params = best
        if best:
            self._best_text.setPlainText(
                json.dumps(best, indent=2, ensure_ascii=False)
            )
            self._btn_apply.setEnabled(True)
            ToastNotification.show_message(
                f"AutoML 搜索完成 | 最佳得分={best.get('best_score', '?')}",
                level="OK",
            )
        else:
            self._best_text.setPlainText("未生成最优参数。")

    def _on_error(self, msg: str) -> None:
        self._log_edit.append(f"<span style='color:#EF4444'>[错误] {msg}</span>")
        ToastNotification.show_message(
            f"AutoML 搜索失败: {msg[:40]}",
            level="ERROR",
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
            config_path = str(Path(__file__).parents[4] / "yolov8" / "config.yaml")
            if tuner.apply_best_params_to_config(config_path):
                ToastNotification.show_message(
                    "最优参数已写回 config.yaml。",
                    level="OK",
                )
            else:
                ToastNotification.show_message(
                    "写回失败，请检查目标路径。",
                    level="ERROR",
                )
        except Exception as exc:
            ToastNotification.show_message(
                f"写回失败: {str(exc)[:40]}",
                level="ERROR",
            )


install_automl_page_sections(AutoMLPage)


__all__ = ["AutoMLPage"]
