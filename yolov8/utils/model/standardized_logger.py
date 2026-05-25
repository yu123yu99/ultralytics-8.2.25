#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — utils.model.standardized_logger
转发到 yolov8.utils.common.standardized_logger
"""
from yolov8.utils.common.standardized_logger import (
    get_logger,
    setup_logging,
    StandardizedLogger,
    LogConfig,
    LogLevel,
    LoggerManager,
    SensitiveDataFilter,
)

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
