#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuration path repair and depth model install actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QUrl

from yolov8.gui.widgets.project_health_page_helpers import (
    ConfigPathIssue,
    ignore_config_path_issue,
    repair_config_path,
)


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


def _show_repair_message(
    self,
    message: str,
    *,
    level: str = "INFO",
    object_name: str = "MutedText",
) -> None:
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, object_name)
        _project_health_facade().ToastNotification.show_message(message, level=level)


def _show_repair_warning(self, message: str, *, level: str = "INFO") -> None:
        _show_repair_message(
            self,
            message,
            level=level,
            object_name="StatusWarningLabel",
        )


def _refresh_repair_panel(self) -> None:
        if not hasattr(self, "_repair_combo"):
            return

        signals_were_blocked = self._repair_combo.blockSignals(True)
        try:
            self._repair_combo.clear()
            for index, issue in enumerate(self._missing_config_paths):
                self._repair_combo.addItem(
                    f"{issue.label}: {issue.raw_path} ({issue.dotted_key})",
                    index,
                )
        finally:
            self._repair_combo.blockSignals(signals_were_blocked)

        has_issue = bool(self._missing_config_paths)
        self._repair_frame.setVisible(has_issue)
        self._refresh_repair_actions()
        if has_issue:
            issue = self._selected_config_path_issue()
            if issue and issue.dotted_key == "vision.depth.model_path":
                self._repair_hint.setText(
                    "MiDaS 深度模型是可选能力，不影响目标检测、训练和评估。"
                    "可选择已有权重，或一键下载并安装。"
                )
            else:
                self._repair_hint.setText(
                    "发现配置路径不存在，可选择本地文件写回 config.yaml。"
                )
        else:
            self._repair_hint.setText("未发现需要修复的配置路径。")


def _refresh_repair_actions(self) -> None:
        issue = self._selected_config_path_issue()
        has_issue = issue is not None
        self._repair_select_btn.setEnabled(has_issue)
        self._repair_copy_btn.setEnabled(has_issue)
        self._repair_create_dir_btn.setEnabled(has_issue)
        self._repair_open_dir_btn.setEnabled(has_issue)
        self._repair_ignore_btn.setEnabled(has_issue)
        if hasattr(self, "_repair_install_depth_btn"):
            thread = self._depth_install_thread
            try:
                is_installing = thread is not None and thread.isRunning()
            except RuntimeError:
                is_installing = False
            self._repair_install_depth_btn.setEnabled(
                has_issue
                and issue.dotted_key == "vision.depth.model_path"
                and not is_installing
            )


def _selected_config_path_issue(self) -> ConfigPathIssue | None:
        if not self._missing_config_paths:
            return None
        index = self._repair_combo.currentData()
        if index is None:
            index = self._repair_combo.currentIndex()
        if not isinstance(index, int) or index < 0 or index >= len(self._missing_config_paths):
            return None
        return self._missing_config_paths[index]


def _on_repair_config_path(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _show_repair_warning(self, "当前没有可修复的配置路径")
            return

        start_dir = str(issue.resolved_path.parent if issue.resolved_path.parent.exists() else self._root_path())
        path, _ = _project_health_facade().QFileDialog.getOpenFileName(
            self,
            f"选择{issue.label}文件",
            start_dir,
            self._file_filter_for_issue(issue),
        )
        if not path:
            return

        try:
            stored_path = _project_health_callable('repair_config_path', repair_config_path)(
                issue.dotted_key,
                path,
                project_root=self._project_root,
            )
        except Exception as exc:
            logger.exception("配置路径修复失败")
            message = f"{issue.label}路径修复失败: {exc}"
            _show_repair_message(self, message, level="ERROR", object_name="StatusErrorLabel")
            return
        _project_health_facade().ToastNotification.show_message(
            f"{issue.label}路径已更新: {stored_path}",
            level="OK",
        )
        self._refresh_health(show_toast=False)


def _on_copy_config_path(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _show_repair_warning(self, "当前没有可复制的配置路径")
            return

        _project_health_facade().QApplication.clipboard().setText(str(issue.resolved_path))
        _show_repair_message(self, f"已复制缺失路径: {issue.label}", level="OK")


def _on_create_config_path_dir(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _show_repair_warning(self, "当前没有可创建的目标目录")
            return

        try:
            issue.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.exception("创建配置路径目录失败")
            _show_repair_message(
                self,
                f"创建目录失败: {exc}",
                level="ERROR",
                object_name="StatusErrorLabel",
            )
            return

        _show_repair_message(self, f"目标目录已创建: {issue.resolved_path.parent}", level="OK")


def _on_open_config_path_dir(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _show_repair_warning(self, "当前没有可打开的目标目录")
            return

        directory = issue.resolved_path.parent
        if not directory.exists():
            _show_repair_warning(self, "目标目录不存在，请先创建目标目录", level="WARN")
            return

        if _project_health_facade().QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            _show_repair_message(self, f"已打开目录: {directory}", level="OK")
        else:
            _show_repair_message(
                self,
                f"无法打开目录: {directory}",
                level="ERROR",
                object_name="StatusErrorLabel",
            )


def _on_ignore_config_path(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _show_repair_warning(self, "当前没有可忽略的配置路径")
            return

        try:
            _project_health_callable('ignore_config_path_issue', ignore_config_path_issue)(issue.dotted_key, project_root=self._project_root)
        except Exception as exc:
            logger.exception("忽略配置路径问题失败")
            message = f"忽略配置项失败: {exc}"
            _show_repair_message(self, message, level="ERROR", object_name="StatusErrorLabel")
            return
        _project_health_facade().ToastNotification.show_message(f"已忽略配置项: {issue.label}", level="OK")
        self._refresh_health(show_toast=False)


def _on_install_depth_model(self) -> None:
        thread = self._depth_install_thread
        try:
            is_running = thread is not None and thread.isRunning()
        except RuntimeError:
            is_running = False
        if is_running:
            _show_repair_warning(self, "深度模型正在安装，请稍候")
            return

        issue = self._selected_config_path_issue()
        if issue is None or issue.dotted_key != "vision.depth.model_path":
            _show_repair_warning(self, "请先选择深度模型缺失项")
            return

        self._repair_install_depth_btn.setEnabled(False)
        self._repair_install_depth_btn.setText("正在安装 MiDaS...")

        thread = None
        try:
            thread = _project_health_facade()._DepthModelInstallThread(
                self._project_root,
                issue.resolved_path,
                self,
            )
            self._depth_install_thread = thread
            thread.install_done.connect(self._on_depth_model_installed)
            thread.install_failed.connect(self._on_depth_model_install_failed)
            thread.finished.connect(self._on_depth_model_install_finished)
            thread.start()
        except Exception as exc:
            logger.exception("深度模型安装任务启动失败")
            self._on_depth_model_install_finished()
            self._on_depth_model_install_failed(f"任务启动失败: {exc}")


def _on_depth_model_installed(self, result) -> None:
        if result.success:
            _project_health_facade().ToastNotification.show_message(result.message, level="OK")
            self._start_health_refresh(show_toast=False)
        else:
            _set_status_label(self, result.message, "StatusErrorLabel")
            self._detail_text.setPlainText(result.message)
            _project_health_facade().ToastNotification.show_message(result.message, level="ERROR")


def _on_depth_model_install_failed(self, message: str) -> None:
        error_message = f"深度模型安装失败: {message}"
        _set_status_label(self, error_message, "StatusErrorLabel")
        self._detail_text.setPlainText(error_message)
        _project_health_facade().ToastNotification.show_message(error_message, level="ERROR")


def _on_depth_model_install_finished(self) -> None:
        thread = self._depth_install_thread
        self._depth_install_thread = None
        self._repair_install_depth_btn.setText("安装 MiDaS（可选）")
        self._refresh_repair_actions()
        delete_later = getattr(thread, "deleteLater", None)
        if callable(delete_later):
            delete_later()


def _root_path(self) -> Path:
        return (self._project_root or Path(__file__).resolve().parents[3]).resolve()


def _file_filter_for_issue(issue: ConfigPathIssue) -> str:
        if "数据" in issue.label:
            return "YAML 配置 (*.yaml *.yml);;所有文件 (*.*)"
        if "模型" in issue.label:
            return "模型文件 (*.pt *.pth *.onnx *.engine);;所有文件 (*.*)"
        return "所有文件 (*.*)"


_REPAIR_METHODS = ('_refresh_repair_panel', '_refresh_repair_actions', '_selected_config_path_issue', '_on_repair_config_path', '_on_copy_config_path', '_on_create_config_path_dir', '_on_open_config_path_dir', '_on_ignore_config_path', '_on_install_depth_model', '_on_depth_model_installed', '_on_depth_model_install_failed', '_on_depth_model_install_finished', '_root_path', '_file_filter_for_issue')


def install_project_health_page_repair_actions(page_cls) -> None:
    for name in _REPAIR_METHODS:
        method = globals()[name]
        if name == "_file_filter_for_issue":
            method = staticmethod(method)
        setattr(page_cls, name, method)
