#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志模块别名
为了向后兼容，提供logger模块作为standardized_logger的别名
"""

from typing import Any, Optional
from pathlib import Path
from yolov8.utils.common.standardized_logger import get_logger as _get_logger, StandardizedLogger, LogConfig, LogLevel, LoggerManager

__all__ = [
    "get_logger",
    "StandardizedLogger",
    "LogConfig",
    "init_logger_config",
    "LogLevel",
    # 向后兼容旧接口
    "setup_logger",
]


def get_logger(name: str = None, config: Optional[LogConfig] = None):
    """
    获取日志器

    Args:
        name: 日志器名称（如果为None，使用调用模块名）
        config: 日志配置（可选）

    Returns:
        StandardizedLogger实例
    """
    if name is None:
        import inspect

        frame = inspect.currentframe()
        if frame and frame.f_back:
            name = frame.f_back.f_globals.get("__name__", "root")
        else:
            name = "root"

    return _get_logger(name, config)


def init_logger_config(config_manager: Any = None):
    """
    从配置管理器初始化日志配置

    Args:
        config_manager: 配置管理器实例（ConfigManager）
    """
    try:
        # 从配置管理器获取日志配置
        log_config = LogConfig()

        if config_manager:
            # 尝试从配置读取日志设置
            log_level = config_manager.get("logging.level", "INFO")
            log_file = config_manager.get("logging.file", "logs/yolov8.log")
            console_output = config_manager.get("logging.console", True)

            from .path import get_path_helper
            path_helper = get_path_helper()
            
            log_config.level = log_level
            log_config.console_level = log_level
            log_config.file_level = "DEBUG"
            
            # 使用 PathHelper 解析最终的日志文件路径
            final_log_path = path_helper.get_main_log_file(create=True)
            log_config.main_log_file = final_log_path.name
            log_config.log_dir = str(final_log_path.parent)
            log_config.console_output = console_output
            log_config.file_output = True

        # 设置默认配置
        LoggerManager.set_default_config(log_config)

    except Exception as e:
        # 如果初始化失败，使用默认配置
        import logging

        logging.warning(f"Failed to initialize logger config: {e}, using defaults")
        LoggerManager.set_default_config(LogConfig())


def setup_logger(name: str = None, config_manager: Any = None) -> StandardizedLogger:
    """
    向后兼容的日志初始化接口。

    旧代码与测试中广泛使用::

        from yolov8.utils.logger import setup_logger
        logger = setup_logger(__name__)

    现在内部直接委托给标准化日志系统：
    - 先调用 init_logger_config(config_manager) 初始化全局日志配置
    - 再通过 get_logger(name) 获取 StandardizedLogger 实例
    """
    # 先根据配置管理器初始化全局日志配置（如果提供）
    init_logger_config(config_manager)
    # 然后返回标准化日志器
    return get_logger(name)
