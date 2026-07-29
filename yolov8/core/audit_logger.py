# -*- coding: utf-8 -*-
"""Compatibility shim for relocated audit_logger module."""

from yolov8.apps.audit_logger import (
    AlertLogRecord,
    AuditLogger,
    DetectionStatsRecord,
    ProtocolOpRecord,
)

__all__ = [
    "AuditLogger",
    "AlertLogRecord",
    "DetectionStatsRecord",
    "ProtocolOpRecord",
]
