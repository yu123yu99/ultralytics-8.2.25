#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志模块兼容层
将 common.logger 中的类重新导出，以支持旧的导入路径
"""

# 从实际位置导入并重新导出
from yolov8.utils.common.logger import (
    get_logger,
    StandardizedLogger,
    LogConfig,
    LogLevel,
    LoggerManager,
    init_logger_config,
    setup_logger,
)

__all__ = [
    "get_logger",
    "StandardizedLogger",
    "LogConfig",
    "LogLevel",
    "LoggerManager",
    "init_logger_config",
    "setup_logger",
]
