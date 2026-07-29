#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Background worker threads for ProjectHealthPage."""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from yolov8.gui.widgets.project_health_page_helpers import (
    collect_field_diagnostics,
    collect_project_health,
)
from yolov8.gui.widgets.project_health_page_installers import install_depth_model
from yolov8.utils.model_artifacts import archive_historical_training_models
from yolov8.utils.yolo_ecosystem_capability_smoke import run_all_ecosystem_capability_smokes


logger = logging.getLogger(__name__)
_install_depth_model = install_depth_model
_archive_historical_training_models = archive_historical_training_models
_collect_field_diagnostics = collect_field_diagnostics
_collect_project_health = collect_project_health
_run_all_ecosystem_capability_smokes = run_all_ecosystem_capability_smokes


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


class _ProjectHealthRefreshThread(QThread):
    """Collect project health results without blocking the GUI event loop."""

    check_done = Signal(object)
    check_failed = Signal(str)

    def __init__(self, project_root: Path | None, parent=None) -> None:
        super().__init__(parent)
        self._project_root = project_root

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            collector = _project_health_callable(
                "collect_project_health", _collect_project_health
            )
            try:
                supports_cancellation = (
                    "stop_requested"
                    in inspect.signature(collector).parameters
                )
            except (TypeError, ValueError):
                supports_cancellation = False
            if supports_cancellation:
                results = collector(
                    self._project_root,
                    stop_requested=self.isInterruptionRequested,
                )
            else:
                results = collector(self._project_root)
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("项目健康检查线程异常")
            self.check_failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            return
        self.check_done.emit(results)


class _DepthModelInstallThread(QThread):
    """后台安装深度模型，避免下载或复制大文件时阻塞界面。"""

    install_done = Signal(object)
    install_failed = Signal(str)

    def __init__(self, project_root: Path | None, target_path: Path, parent=None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._target_path = target_path

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            result = _project_health_callable('install_depth_model', _install_depth_model)(
                project_root=self._project_root,
                target_path=self._target_path,
            )
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("深度模型安装线程异常")
            self.install_failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            return
        self.install_done.emit(result)


class _ArchiveTrainingModelsThread(QThread):
    """后台归档历史训练模型，避免复制大文件时阻塞界面。"""

    archive_done = Signal(object)
    archive_failed = Signal(str)

    def __init__(self, project_root: Path | None, parent=None) -> None:
        super().__init__(parent)
        self._project_root = project_root

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            result = _project_health_callable('archive_historical_training_models', _archive_historical_training_models)(project_root=self._project_root)
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("历史训练模型归档线程异常")
            self.archive_failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            return
        self.archive_done.emit(result)


class _FieldDiagnosticsThread(QThread):
    """后台执行实机自检，避免摄像头/CUDA 探测阻塞 GUI。"""

    diagnostics_done = Signal(object)
    diagnostics_failed = Signal(str)

    def __init__(self, project_root: Path | None, parent=None) -> None:
        super().__init__(parent)
        self._project_root = project_root

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            results = _project_health_callable('collect_field_diagnostics', _collect_field_diagnostics)(self._project_root)
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("一键实机自检线程异常")
            self.diagnostics_failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            return
        self.diagnostics_done.emit(results)


class _EcosystemCapabilitySmokeThread(QThread):
    """后台执行外部生态能力 smoke，避免真实桥接验证阻塞健康中心界面。"""

    smoke_done = Signal(object)
    smoke_failed = Signal(str)

    def __init__(self, project_root: Path | None, parent=None) -> None:
        super().__init__(parent)
        self._project_root = project_root

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            results = _project_health_callable('run_all_ecosystem_capability_smokes', _run_all_ecosystem_capability_smokes)(project_root=self._project_root)
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("外部生态能力 smoke 执行异常")
            self.smoke_failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            return
        self.smoke_done.emit(results)
