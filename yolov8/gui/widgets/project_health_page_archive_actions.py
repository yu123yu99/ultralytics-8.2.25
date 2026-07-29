#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Historical model archive actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys


logger = logging.getLogger(__name__)


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


def _set_status_label(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)


def _show_archive_message(self, message: str, *, object_name: str = "MutedText") -> None:
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, object_name)


def _set_archive_action_state(self, running: bool) -> None:
        if hasattr(self, "_archive_models_btn"):
            self._archive_models_btn.setEnabled(not running)
            self._archive_models_btn.setText("归档中..." if running else "归档历史模型")
        if hasattr(self, "_archive_models_action"):
            self._archive_models_action.setEnabled(not running)
            self._archive_models_action.setText("归档中..." if running else "归档历史模型")


def _on_archive_training_models(self) -> None:
        if self._archive_models_thread and self._archive_models_thread.isRunning():
            message = "历史模型归档任务正在进行中，请稍候。"
            _show_archive_message(self, message, object_name="StatusWarningLabel")
            _project_health_facade().ToastNotification.show_message(message, level="INFO")
            return

        self._set_archive_action_state(True)
        _show_archive_message(self, "正在归档 runs 目录中的历史训练模型...")
        try:
            self._archive_models_thread = _project_health_facade()._ArchiveTrainingModelsThread(self._project_root, self)
            self._archive_models_thread.archive_done.connect(self._on_archive_training_models_done)
            self._archive_models_thread.archive_failed.connect(self._on_archive_training_models_failed)
            self._archive_models_thread.finished.connect(self._on_archive_training_models_finished)
            self._archive_models_thread.start()
        except Exception as exc:
            logger.exception("历史模型归档任务启动失败")
            self._on_archive_training_models_finished()
            self._on_archive_training_models_failed(f"任务启动失败: {exc}")


def _on_archive_training_models_done(self, result) -> None:
        archived_models = len(getattr(result, "archived_rel_paths", []) or [])
        discovered_runs = int(getattr(result, "discovered_runs", 0) or 0)
        archived_runs = int(getattr(result, "archived_runs", 0) or 0)

        self._refresh_health(show_toast=False)
        if archived_models <= 0:
            _show_archive_message(self, "未发现可归档的历史训练模型。", object_name="StatusWarningLabel")
            _project_health_facade().ToastNotification.show_message("未发现 runs 目录中的历史训练模型。", level="INFO")
            return

        _show_archive_message(self, f"已归档 {archived_models} 个模型文件，来自 {archived_runs}/{discovered_runs} 个训练运行。")
        _project_health_facade().ToastNotification.show_message(
            f"历史模型归档完成：{archived_models} 个文件已进入统一模型目录。",
            level="OK",
        )
        self.model_assets_updated.emit(list(getattr(result, "archived_rel_paths", []) or []))


def _on_archive_training_models_failed(self, message: str) -> None:
        error_message = f"历史模型归档失败: {message}"
        _show_archive_message(self, error_message, object_name="StatusErrorLabel")
        _project_health_facade().ToastNotification.show_message(error_message, level="ERROR")


def _on_archive_training_models_finished(self) -> None:
        self._set_archive_action_state(False)
        self._archive_models_thread = None


_ARCHIVE_METHODS = ('_set_archive_action_state', '_on_archive_training_models', '_on_archive_training_models_done', '_on_archive_training_models_failed', '_on_archive_training_models_finished')


def install_project_health_page_archive_actions(page_cls) -> None:
    for name in _ARCHIVE_METHODS:
        setattr(page_cls, name, globals()[name])
