#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一错误管理模块 (Consolidated Error Management)
整合并提供了对核心推理、训练及 GUI 的统一错误处理、重试及诊断能力。
"""

import os
import sys
import time
import json
import logging
import threading
import traceback
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, List, Any, Callable, Type, Tuple, Union

logger = logging.getLogger(__name__)

# --- 1. 基础数据结构 ---

class ErrorCategory(Enum):
    VALIDATION_ERROR = "validation"
    RESOURCE_ERROR = "resource"
    NETWORK_ERROR = "network"
    MODEL_ERROR = "model"
    DATA_ERROR = "data"
    SYSTEM_ERROR = "system"
    GPU_ERROR = "gpu"
    FILE_ERROR = "file"
    CONFIG_ERROR = "config"
    PERMISSION_ERROR = "permission"
    UNKNOWN_ERROR = "unknown"

class FriendlyError(Exception):
    """具有清晰解决方案建议的错误基类"""
    def __init__(self, message: str, suggestion: Optional[str] = None, details: Optional[Dict] = None):
        self.message = message
        self.suggestion = suggestion
        self.details = details or {}
        super().__init__(self.format_message())

    def format_message(self) -> str:
        lines = ["", "=" * 60, f"❌ 错误: {self.message}", "=" * 60]
        if self.suggestion:
            lines.append(f"\n💡 建议: {self.suggestion}")
        lines.append("=" * 60)
        return "\n".join(lines)

# --- 2. 核心装饰器与功能类 ---

class ErrorStrategy:
    """错误处理策略（重试次数、回退值等）"""

    def __init__(
        self,
        retry_count: int = 3,
        delay: float = 1.0,
        exceptions: tuple = (Exception,),
        fallback_value=None,
    ):
        self.retry_count = retry_count
        self.delay = delay
        self.exceptions = exceptions
        self.fallback_value = fallback_value


class EnhancedErrorHandler:
    """
    装饰器类：用于增强函数的重试与错误处理能力。

    支持两种调用风格：
      1. @EnhancedErrorHandler(ErrorCategory.NETWORK_ERROR, strategy=ErrorStrategy(...))
      2. @EnhancedErrorHandler(max_retries=3, delay=1, ...)  # 旧风格（向后兼容）
    """

    def __init__(
        self,
        category_or_max_retries=None,
        strategy: Optional["ErrorStrategy"] = None,
        *,
        max_retries: int = 3,
        delay: float = 1.0,
        exceptions: tuple = (Exception,),
        fallback_value=None,
    ):
        # 风格1：第一个参数是 ErrorCategory
        if isinstance(category_or_max_retries, ErrorCategory):
            self.category = category_or_max_retries
            if strategy is not None:
                self.max_retries = strategy.retry_count
                self.delay = strategy.delay
                self.exceptions = strategy.exceptions
                self.fallback_value = strategy.fallback_value
            else:
                self.max_retries = max_retries
                self.delay = delay
                self.exceptions = exceptions
                self.fallback_value = fallback_value
        # 风格2：第一个参数是整数（旧版 max_retries）
        elif isinstance(category_or_max_retries, int):
            self.category = None
            self.max_retries = category_or_max_retries
            self.delay = delay
            self.exceptions = exceptions
            self.fallback_value = fallback_value
        # 风格3：无位置参数，全部使用关键字参数
        else:
            self.category = None
            self.max_retries = max_retries
            self.delay = delay
            self.exceptions = exceptions
            self.fallback_value = fallback_value

    def __call__(self, func):
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_ex = None
            for i in range(self.max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except self.exceptions as e:
                    last_ex = e
                    if i < self.max_retries:
                        time.sleep(self.delay)
                        cat = f"[{self.category.value}] " if self.category else ""
                        logger.warning(f"{cat}重试 {func.__name__} ({i+1}/{self.max_retries}): {e}")
                    else:
                        break
            if self.fallback_value is not None:
                return self.fallback_value
            if last_ex:
                raise last_ex
            return None

        return wrapper


class UnifiedErrorHandler:
    """统一错误处理器核心 (具备事件分发能力)"""
    _observers: List[Callable[[Dict[str, Any]], None]] = []
    
    @classmethod
    def add_observer(cls, observer: Callable[[Dict[str, Any]], None]):
        """添加错误观察者"""
        if observer not in cls._observers:
            cls._observers.append(observer)

    @classmethod
    def remove_observer(cls, observer: Callable[[Dict[str, Any]], None]):
        """移除错误观察者"""
        if observer in cls._observers:
            cls._observers.remove(observer)
            
    @classmethod
    def notify_observers(cls, error_info: Dict[str, Any]):
        """通知所有观察者"""
        for observer in cls._observers:
            try:
                observer(error_info)
            except Exception as e:
                logger.error(f"通知错误观察者失败: {e}")

    @staticmethod
    def handle_error(error: Exception, logger_obj=None, context: str = None, exit_on_error: bool = False, exit_code: int = 1, error_category: Optional[ErrorCategory] = None):
        log = logger_obj or logger
        msg = f"捕获到异常: {error} | 上下文: {context or '未知'}"
        if error_category:
            msg = f"[{error_category.value}] " + msg
            
        log.error(msg)
        
        # 构建并通知给观察者
        error_info = {
            "message": str(error),
            "context": context or "",
            "severity": "CRITICAL" if exit_on_error else "ERROR"
        }
        UnifiedErrorHandler.notify_observers(error_info)

        if exit_on_error:
            sys.exit(exit_code)

# --- 3. 辅助函数与向后兼容接口 ---

def handle_error(error: Exception, logger_obj=None, context: str = None, exit_on_error: bool = False, exit_code: int = 1):
    UnifiedErrorHandler.handle_error(error, logger_obj, context, exit_on_error, exit_code)

def safe_call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as e:
        handle_error(e, context=f"Safe call: {func.__name__}")
        return None

def safe_import(module_name: str, package=None) -> Any:
    import importlib
    try:
        return importlib.import_module(module_name, package=package)
    except (ImportError, ModuleNotFoundError):
        return None

def error_handler(
    *,
    context: str = "",
    exit_on_error: bool = False,
    exit_code: int = 1,
    logger_obj=None,
):
    """Compatibility decorator for legacy `@error_handler(...)` call sites."""
    def decorator(func):
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as error:
                UnifiedErrorHandler.handle_error(
                    error,
                    logger_obj=logger_obj,
                    context=context or func.__name__,
                    exit_on_error=exit_on_error,
                    exit_code=exit_code,
                )
                raise

        return wrapper

    return decorator

def handle_model_errors(func):
    return EnhancedErrorHandler(max_retries=1, exceptions=(Exception,))(func)

def handle_file_errors(func):
    return EnhancedErrorHandler(max_retries=2, exceptions=(IOError, FileNotFoundError))(func)

class ErrorHandler:
    """向后兼容的静态接口类 (用于测试文件)"""
    @staticmethod
    def handle_error(error, logger_obj=None, context=None, exit_on_error=False, exit_code=1):
        handle_error(error, logger_obj, context, exit_on_error, exit_code)
    
    @staticmethod
    def safe_call(func, *args, **kwargs):
        return safe_call(func, *args, **kwargs)

# 别名与快捷导出
__all__ = [
    "ErrorCategory", "FriendlyError", "EnhancedErrorHandler", "UnifiedErrorHandler",
    "ErrorHandler", "handle_error", "safe_call", "safe_import", 
    "handle_model_errors", "handle_file_errors", "error_handler"
]
