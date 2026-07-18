#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small helpers for operation status labels."""
from __future__ import annotations

from PySide6.QtWidgets import QLabel


STATUS_ERROR = "StatusErrorLabel"
STATUS_WARNING = "StatusWarningLabel"
STATUS_RUNNING = STATUS_WARNING
STATUS_SUCCESS = "StatusSuccessLabel"


def set_status_label(label: QLabel, text: str, object_name: str) -> None:
    """Update a QLabel text and refresh dynamic objectName styling."""
    label.setText(str(text or ""))
    label.setObjectName(object_name)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()
