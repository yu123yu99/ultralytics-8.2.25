#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers extracted from NotificationHubPage."""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

_BG = "#0D1117"
_SURFACE = "#161B22"
_BORDER = "#21262D"
_ACCENT = "#00E5FF"
_SUCCESS = "#10B981"
_ERROR = "#EF4444"
_WARN = "#F59E0B"
_TEXT = "#E6EDF3"
_MUTED = "#6E7681"

_GROUP_STYLE = f"""
    QGroupBox {{
        border: 1px solid {_BORDER};
        border-radius: 8px;
        margin-top: 14px;
        padding: 12px 14px;
        color: {_MUTED};
        font-size: 11px;
        font-weight: 600;
        background: {_SURFACE};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 8px;
        color: {_TEXT};
        font-size: 12px;
    }}
"""


class _TestSendThread(QThread):
    """Run notification test sending off the UI thread."""

    result_ready = Signal(dict)

    def run(self) -> None:
        try:
            from yolov8.core.notification_hub import NotificationHub

            hub = NotificationHub.instance()
            results = hub.test_send()
            self.result_ready.emit(results)
        except Exception as exc:
            logger.error("[NotifPage] test send failed: %s", exc, exc_info=True)
            self.result_ready.emit({"error": str(exc)})


__all__ = [
    "_ACCENT",
    "_BG",
    "_BORDER",
    "_ERROR",
    "_GROUP_STYLE",
    "_MUTED",
    "_SUCCESS",
    "_SURFACE",
    "_TEXT",
    "_TestSendThread",
    "_WARN",
]
