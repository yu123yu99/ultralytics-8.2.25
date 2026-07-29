#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers extracted from NotificationHubPage."""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

_SUCCESS = "#10B981"
_ERROR = "#EF4444"
_WARN = "#F59E0B"
_MUTED = "#6E7681"


class _TestSendThread(QThread):
    """Run notification test sending off the UI thread."""

    result_ready = Signal(dict)

    def __init__(self, config, parent=None) -> None:
        super().__init__(parent)
        self._config = config

    def run(self) -> None:
        try:
            from yolov8.core.notification_hub import NotificationHub

            hub = NotificationHub.instance(self._config)
            results = hub.test_send()
            self.result_ready.emit(results)
        except Exception as exc:
            logger.error("[NotifPage] test send failed: %s", exc, exc_info=True)
            self.result_ready.emit({"error": str(exc)})


__all__ = [
    "_ERROR",
    "_MUTED",
    "_SUCCESS",
    "_TestSendThread",
    "_WARN",
]
