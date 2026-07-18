"""Background worker for explicit Runtime Guard notification channel probes."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QThread, Signal

from yolov8.utils.ops_runtime_inspection import (
    probe_runtime_guard_notification_channels,
)
from yolov8.utils.runtime_guard_delivery_maintenance import (
    maintain_runtime_guard_delivery_database,
)

logger = logging.getLogger(__name__)


class RuntimeGuardNotificationProbeThread(QThread):
    """Run real channel probes without blocking the GUI thread."""

    result_ready = Signal(dict)

    def __init__(self, config: Any = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config

    def run(self) -> None:
        try:
            result = probe_runtime_guard_notification_channels(config=self._config)
        except Exception as exc:
            logger.error(
                "Runtime Guard notification probe failed: %s",
                exc,
                exc_info=True,
            )
            result = {
                "status": "error",
                "channels": {},
                "enabled_count": 0,
                "healthy_count": 0,
                "failed_count": 0,
                "checked_at": "",
                "error": str(exc),
            }
        self.result_ready.emit(result)


class RuntimeGuardDeliveryMaintenanceThread(QThread):
    """Run SQLite integrity, backup, checkpoint, and VACUUM off the GUI thread."""

    result_ready = Signal(dict)

    def __init__(
        self,
        config: Any = None,
        *,
        project_root=None,
        force_backup: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._project_root = project_root
        self._force_backup = bool(force_backup)

    def run(self) -> None:
        try:
            result = maintain_runtime_guard_delivery_database(
                project_root=self._project_root,
                config=self._config,
                force_backup=self._force_backup,
            )
        except Exception as exc:
            logger.error(
                "Runtime Guard delivery database maintenance failed: %s",
                exc,
                exc_info=True,
            )
            result = {
                "status": "error",
                "integrity": "error",
                "actions": [],
                "error": str(exc),
            }
        self.result_ready.emit(result)


__all__ = [
    "RuntimeGuardDeliveryMaintenanceThread",
    "RuntimeGuardNotificationProbeThread",
]
