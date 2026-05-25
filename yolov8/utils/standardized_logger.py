#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标准化日志模块兼容层
将 common.standardized_logger 中的类重新导出，以支持旧的导入路径
"""

# 从实际位置导入并重新导出
from yolov8.utils.common.standardized_logger import (
    get_logger,
    setup_logging,
    StandardizedLogger,
    LogConfig,
    LogLevel,
    LoggerManager,
    SensitiveDataFilter,
)

# 兼容别名：部分测试导入 setup_logger
setup_logger = setup_logging

__all__ = [
    "get_logger",
    "setup_logger",
    "setup_logging",
    "StandardizedLogger",
    "SensitiveDataFilter",
    "LogConfig",
    "LogLevel",
    "LoggerManager",
]
