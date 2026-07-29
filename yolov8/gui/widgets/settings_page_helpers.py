#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper utilities extracted from SettingsPage."""
from __future__ import annotations

from threading import Event

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QGroupBox

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    install_ecosystem_runtime,
)
from yolov8.utils.ppyoloe_runtime import prepare_ppyoloe_runtime
from yolov8.utils.yolo_legacy_runtime import (
    install_all_legacy_runtimes,
    install_legacy_runtime,
)

def _make_group(title: str) -> QGroupBox:
    group = QGroupBox(title)
    group.setObjectName("SettingsGroup")
    return group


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
        self._stop_event = Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def run(self) -> None:
        config = GUIConfigManager()

        def emit_step(message: str) -> None:
            self.progress.emit(message)

        try:
            if self._family == "ppyoloe":
                result = prepare_ppyoloe_runtime(
                    config=config,
                    on_step=emit_step,
                    is_cancelled=self._stop_event.is_set,
                )
            elif self._family:
                result = install_ecosystem_runtime(
                    self._family,
                    config=config,
                    on_step=emit_step,
                    install_requirements=True,
                )
            else:
                result = []
                for family in EXTERNAL_YOLO_FAMILIES:
                    if self._stop_event.is_set():
                        break
                    if family == "ppyoloe":
                        item = prepare_ppyoloe_runtime(
                            config=config,
                            on_step=emit_step,
                            is_cancelled=self._stop_event.is_set,
                        )
                    else:
                        item = install_ecosystem_runtime(
                            family,
                            config=config,
                            on_step=emit_step,
                            install_requirements=True,
                        )
                    result.append(item)
            self.done.emit(result)
        except Exception as exc:
            self.done.emit(exc)


__all__ = [
    "_BackupThread",
    "_EcosystemRuntimeInstallThread",
    "_LegacyRuntimeInstallThread",
    "_RestoreThread",
    "_make_group",
]
