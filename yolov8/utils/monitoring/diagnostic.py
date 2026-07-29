#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断工具模块（向后兼容层）
已整合到 error_management.py
"""

import warnings
from yolov8.utils.system.error_service import DiagnosticIssue as DiagnosticIssue
from yolov8.utils.system.error_service import DiagnosticTool as DiagnosticTool

__all__ = ["DiagnosticTool", "DiagnosticIssue"]

warnings.warn(
    "diagnostic.py 已废弃，请直接从 yolov8.utils.error_management 导入。",
    DeprecationWarning,
    stacklevel=2,
)
