#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper utilities extracted from SettingsPage."""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QGroupBox

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_runtime import (
    install_all_ecosystem_runtimes,
    install_ecosystem_runtime,
)
from yolov8.utils.yolo_legacy_runtime import (
    install_all_legacy_runtimes,
    install_legacy_runtime,
)

def _make_group(title: str) -> QGroupBox:
    group = QGroupBox(title)
    group.setStyleSheet(
        """
        QGroupBox {
            border: 1px solid #30363D;
            border-radius: 6px;
            margin-top: 12px;
            padding: 10px 12px;
            color: #6B7280;
            font-size: 11px;
            font-weight: 600;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 8px;
            color: #9CA3AF;
            font-size: 12px;
        }
    """
    )
    return group


def _btn_style(color: str) -> str:
    return (
        f"QPushButton {{ background: {color}22; color: {color}; border: 1px solid {color}44; "
        f"border-radius: 5px; padding: 5px 14px; font-size: 12px; }}"
        f"QPushButton:hover {{ background: {color}44; }}"
        f"QPushButton:disabled {{ opacity: 0.5; }}"
    )


class _BackupThread(QThread):
    done = Signal(str)

    def run(self) -> None:
        try:
            from yolov8.core.backup_scheduler import BackupScheduler

            path = BackupScheduler.instance().backup_now()
            self.done.emit(path)
        except Exception:
            self.done.emit("")


class _RestoreThread(QThread):
    done = Signal(bool)

    def __init__(self, zip_path: str, parent=None):
        super().__init__(parent)
        self._zip = zip_path

    def run(self) -> None:
        try:
            from yolov8.core.backup_scheduler import BackupScheduler

            ok = BackupScheduler.instance().restore(self._zip)
            self.done.emit(ok)
        except Exception:
            self.done.emit(False)


class _LegacyRuntimeInstallThread(QThread):
    progress = Signal(str)
    done = Signal(object)

    def __init__(self, family: str = "", parent=None):
        super().__init__(parent)
        self._family = family

    def run(self) -> None:
        config = GUIConfigManager()

        def emit_step(message: str) -> None:
            self.progress.emit(message)

        try:
            if self._family:
                result = install_legacy_runtime(
                    self._family,
                    config=config,
                    on_step=emit_step,
                    install_requirements=True,
                )
            else:
                result = install_all_legacy_runtimes(
                    config=config,
                    on_step=emit_step,
                    install_requirements=True,
                )
            self.done.emit(result)
        except Exception as exc:
            self.done.emit(exc)


class _EcosystemRuntimeInstallThread(QThread):
    progress = Signal(str)
    done = Signal(object)

    def __init__(self, family: str = "", parent=None):
        super().__init__(parent)
        self._family = family

    def run(self) -> None:
        config = GUIConfigManager()

        def emit_step(message: str) -> None:
            self.progress.emit(message)

        try:
            if self._family:
                result = install_ecosystem_runtime(
                    self._family,
                    config=config,
                    on_step=emit_step,
                    install_requirements=True,
                )
            else:
                result = install_all_ecosystem_runtimes(
                    config=config,
                    on_step=emit_step,
                    install_requirements=True,
                )
            self.done.emit(result)
        except Exception as exc:
            self.done.emit(exc)


__all__ = [
    "_BackupThread",
    "_EcosystemRuntimeInstallThread",
    "_LegacyRuntimeInstallThread",
    "_RestoreThread",
    "_btn_style",
    "_make_group",
]
