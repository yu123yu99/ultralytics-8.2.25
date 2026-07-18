"""Background workers for Runtime Guard delivery backup recovery workflows."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from yolov8.utils.runtime_guard_delivery_maintenance import (
    StaleRuntimeGuardDeliveryPreviewError,
    list_runtime_guard_delivery_backups,
    list_runtime_guard_delivery_recovery_audits,
    preview_runtime_guard_delivery_backup,
    restore_runtime_guard_delivery_backup,
)

logger = logging.getLogger(__name__)


class RuntimeGuardDeliveryBackupListThread(QThread):
    """Validate and list all managed delivery database backups."""

    result_ready = Signal(dict)

    def __init__(self, config: Any = None, *, project_root=None, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._project_root = project_root

    def run(self) -> None:
        try:
            backups = list_runtime_guard_delivery_backups(
                project_root=self._project_root,
                config=self._config,
            )
            audits = list_runtime_guard_delivery_recovery_audits(
                project_root=self._project_root,
                config=self._config,
            )
            result = {
                "status": "ok",
                "backups": backups,
                "audits": audits,
                "error": "",
            }
        except Exception as exc:
            logger.error("Delivery backup listing failed: %s", exc, exc_info=True)
            result = {
                "status": "error",
                "backups": [],
                "audits": [],
                "error": str(exc),
            }
        self.result_ready.emit(result)


class RuntimeGuardDeliveryBackupPreviewThread(QThread):
    """Calculate the exact impact of restoring one managed backup."""

    result_ready = Signal(dict)

    def __init__(
        self,
        backup_path: str | Path,
        config: Any = None,
        *,
        project_root=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backup_path = str(backup_path)
        self._config = config
        self._project_root = project_root

    def run(self) -> None:
        try:
            result = preview_runtime_guard_delivery_backup(
                self._backup_path,
                project_root=self._project_root,
                config=self._config,
            )
        except Exception as exc:
            logger.error("Delivery backup preview failed: %s", exc, exc_info=True)
            result = {
                "status": "blocked",
                "restorable": False,
                "backup": {"backup_path": self._backup_path},
                "current": {},
                "impact": {},
                "warnings": [],
                "error": str(exc),
            }
        self.result_ready.emit(result)


class RuntimeGuardDeliveryRestoreThread(QThread):
    """Restore one validated backup without blocking the GUI thread."""

    result_ready = Signal(dict)

    def __init__(
        self,
        backup_path: str | Path,
        preview_token: str,
        config: Any = None,
        *,
        project_root=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backup_path = str(backup_path)
        self._preview_token = str(preview_token)
        self._config = config
        self._project_root = project_root

    def run(self) -> None:
        try:
            result = restore_runtime_guard_delivery_backup(
                self._backup_path,
                project_root=self._project_root,
                config=self._config,
                preview_token=self._preview_token,
            )
        except StaleRuntimeGuardDeliveryPreviewError as exc:
            logger.warning("Delivery backup preview expired: %s", exc)
            result = {
                "status": "stale",
                "integrity": "error",
                "actions": [],
                "database_path": "",
                "error": str(exc),
            }
        except Exception as exc:
            logger.error("Delivery backup restore failed: %s", exc, exc_info=True)
            result = {
                "status": "error",
                "integrity": "error",
                "actions": [],
                "database_path": "",
                "error": str(exc),
            }
        self.result_ready.emit(result)


__all__ = [
    "RuntimeGuardDeliveryBackupListThread",
    "RuntimeGuardDeliveryBackupPreviewThread",
    "RuntimeGuardDeliveryRestoreThread",
]
