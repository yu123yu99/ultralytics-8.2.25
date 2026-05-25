#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一错误服务模块 (Error Service)
项目官方推荐的错误处理入口，整合了诊断、自愈、日志及告警功能。
"""

from yolov8.utils.common.error_management import (
    ErrorCategory,
    ErrorStrategy,
    FriendlyError,
    UnifiedErrorHandler,
    EnhancedErrorHandler,
    safe_import,
    safe_call,
    error_handler,
)

# 以下是为测试与上层兼容性提供的最小桩代码/数据类
from dataclasses import dataclass
from typing import Callable, Any

@dataclass
class RecoveryResult:
    success: bool = False
    retry_count: int = 0
    final_error: Exception = None

class EnhancedAutoRecovery:
    def __init__(self, logger=None):
        self.logger = logger
        
    def handle_with_auto_recovery(self, func: Callable, *args: Any, **kwargs: Any) -> RecoveryResult:
        try:
            func(*args, **kwargs)
            return RecoveryResult(success=True, retry_count=0)
        except Exception as e:
            return RecoveryResult(success=False, retry_count=0, final_error=e)

# 空桩类应对废弃引用
class ErrorContext: pass
class RecoveryAction: pass
class ModelNotFoundError(Exception): pass
class APIKeyMissingError(Exception): pass
class DiagnosticIssue: pass
class DiagnosticTool: pass
class CrashRecoveryManager: pass
default_auto_recovery = EnhancedAutoRecovery()

# 定义单例别名
error_svc = UnifiedErrorHandler()
diag_tool = DiagnosticTool()

__all__ = [
    "ErrorCategory", "ErrorContext", "ErrorStrategy", "RecoveryAction", "RecoveryResult",
    "FriendlyError", "ModelNotFoundError", "APIKeyMissingError", "UnifiedErrorHandler",
    "EnhancedErrorHandler", "DiagnosticTool", "DiagnosticIssue", "CrashRecoveryManager",
    "EnhancedAutoRecovery", "safe_import", "safe_call", "error_handler", "default_auto_recovery",
    "error_svc", "diag_tool"
]
