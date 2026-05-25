#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility shim for legacy unified error handler imports."""

from yolov8.utils.common.error_management import (
    EnhancedErrorHandler,
    ErrorCategory,
    ErrorHandler,
    ErrorStrategy,
    FriendlyError,
    UnifiedErrorHandler,
    error_handler,
    handle_error,
    handle_file_errors,
    handle_model_errors,
    safe_call,
    safe_import as _safe_import,
)


def safe_import(module_name: str, package=None, logger_obj=None):
    """Accept the legacy 2/3-argument call signatures and ignore logger objects."""
    _ = logger_obj
    return _safe_import(module_name, package=package)


__all__ = [
    "EnhancedErrorHandler",
    "ErrorCategory",
    "ErrorHandler",
    "ErrorStrategy",
    "FriendlyError",
    "UnifiedErrorHandler",
    "error_handler",
    "handle_error",
    "handle_file_errors",
    "handle_model_errors",
    "safe_call",
    "safe_import",
]
