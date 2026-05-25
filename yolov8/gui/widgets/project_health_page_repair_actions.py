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


def _refresh_repair_panel(self) -> None:
        if not hasattr(self, "_repair_combo"):
            return

        self._repair_combo.blockSignals(True)
        self._repair_combo.clear()
        for index, issue in enumerate(self._missing_config_paths):
            self._repair_combo.addItem(
                f"{issue.label}: {issue.raw_path} ({issue.dotted_key})",
                index,
            )
        self._repair_combo.blockSignals(False)

        has_issue = bool(self._missing_config_paths)
        self._repair_frame.setVisible(has_issue)
        self._refresh_repair_actions()
        if has_issue:
            self._repair_hint.setText("发现配置路径不存在，可选择本地文件写回 config.yaml。")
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
            self._repair_install_depth_btn.setEnabled(
                has_issue and issue.dotted_key == "vision.depth.model_path"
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
            _project_health_facade().ToastNotification.show_message("当前没有可修复的配置路径", level="INFO")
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

        stored_path = _project_health_callable('repair_config_path', repair_config_path)(
            issue.dotted_key,
            path,
            project_root=self._project_root,
        )
        _project_health_facade().ToastNotification.show_message(
            f"{issue.label}路径已更新: {stored_path}",
            level="OK",
        )
        self._refresh_health(show_toast=False)


def _on_copy_config_path(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _project_health_facade().ToastNotification.show_message("当前没有可复制的配置路径", level="INFO")
            return

        _project_health_facade().QApplication.clipboard().setText(str(issue.resolved_path))
        _project_health_facade().ToastNotification.show_message(f"已复制缺失路径: {issue.label}", level="OK")


def _on_create_config_path_dir(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _project_health_facade().ToastNotification.show_message("当前没有可创建的目标目录", level="INFO")
            return

        try:
            issue.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.exception("创建配置路径目录失败")
            _project_health_facade().ToastNotification.show_message(f"创建目录失败: {exc}", level="ERROR")
            return

        _project_health_facade().ToastNotification.show_message(f"目标目录已创建: {issue.resolved_path.parent}", level="OK")


def _on_open_config_path_dir(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _project_health_facade().ToastNotification.show_message("当前没有可打开的目标目录", level="INFO")
            return

        directory = issue.resolved_path.parent
        if not directory.exists():
            _project_health_facade().ToastNotification.show_message("目标目录不存在，请先创建目标目录", level="WARN")
            return

        if _project_health_facade().QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            _project_health_facade().ToastNotification.show_message(f"已打开目录: {directory}", level="OK")
        else:
            _project_health_facade().ToastNotification.show_message(f"无法打开目录: {directory}", level="ERROR")


def _on_ignore_config_path(self) -> None:
        issue = self._selected_config_path_issue()
        if issue is None:
            _project_health_facade().ToastNotification.show_message("当前没有可忽略的配置路径", level="INFO")
            return

        _project_health_callable('ignore_config_path_issue', ignore_config_path_issue)(issue.dotted_key, project_root=self._project_root)
        _project_health_facade().ToastNotification.show_message(f"已忽略配置项: {issue.label}", level="OK")
        self._refresh_health(show_toast=False)


def _on_install_depth_model(self) -> None:
        if self._depth_install_thread and self._depth_install_thread.isRunning():
            _project_health_facade().ToastNotification.show_message("深度模型正在安装，请稍候", level="INFO")
            return

        issue = self._selected_config_path_issue()
        if issue is None or issue.dotted_key != "vision.depth.model_path":
            _project_health_facade().ToastNotification.show_message("请先选择深度模型缺失项", level="INFO")
            return

        self._repair_install_depth_btn.setEnabled(False)
        self._repair_install_depth_btn.setText("正在安装...")

        self._depth_install_thread = _project_health_facade()._DepthModelInstallThread(
            self._project_root,
            issue.resolved_path,
            self,
        )
        self._depth_install_thread.install_done.connect(self._on_depth_model_installed)
        self._depth_install_thread.install_failed.connect(self._on_depth_model_install_failed)
        self._depth_install_thread.finished.connect(self._on_depth_model_install_finished)
        self._depth_install_thread.start()


def _on_depth_model_installed(self, result) -> None:
        if result.success:
            _project_health_facade().ToastNotification.show_message(result.message, level="OK")
            self._refresh_health(show_toast=False)
        else:
            _project_health_facade().ToastNotification.show_message(result.message, level="ERROR")


def _on_depth_model_install_failed(self, message: str) -> None:
        _project_health_facade().ToastNotification.show_message(f"深度模型安装失败: {message}", level="ERROR")


def _on_depth_model_install_finished(self) -> None:
        self._repair_install_depth_btn.setText("下载/安装深度模型")
        self._depth_install_thread = None
        self._refresh_repair_actions()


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
