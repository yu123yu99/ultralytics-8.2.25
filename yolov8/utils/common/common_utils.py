#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数库
统一管理重复的工具函数，消除代码重复
"""

import os
import shutil
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
from functools import wraps

try:
    from yolov8.utils.common.standardized_logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


# ==================== 文件操作工具 ====================


def get_dir_size(directory: Union[str, Path]) -> int:
    """
    获取目录大小（字节）

    Args:
        directory: 目录路径

    Returns:
        目录总大小（字节）
    """
    total_size = 0
    try:
        dir_path = Path(directory)
        if not dir_path.exists():
            return 0

        for item in dir_path.rglob("*"):
            if item.is_file():
                try:
                    total_size += item.stat().st_size
                except (OSError, PermissionError):
                    pass
    except Exception as e:
        logger.warning(f"计算目录大小失败 {directory}: {e}")

    return total_size


def format_size(size_bytes: int) -> str:
    """
    格式化文件大小

    Args:
        size_bytes: 字节数

    Returns:
        格式化后的大小字符串
    """
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def archive_assets(source_dir: Union[str, Path], archive_path: Union[str, Path], compression: str = "zip") -> bool:
    """
    归档资产文件

    Args:
        source_dir: 源目录
        archive_path: 归档文件路径
        compression: 压缩格式 ('zip', 'tar', 'gztar')

    Returns:
        是否成功
    """
    try:
        source = Path(source_dir)
        archive = Path(archive_path)

        if not source.exists():
            logger.error(f"源目录不存在: {source_dir}")
            return False

        # 确保归档目录存在
        archive.parent.mkdir(parents=True, exist_ok=True)

        # 创建归档
        shutil.make_archive(str(archive.with_suffix("")), compression, str(source))

        logger.info(f"归档完成: {archive_path}")
        return True
    except Exception as e:
        logger.error(f"归档失败 {source_dir} -> {archive_path}: {e}")
        return False


# ==================== 缓存管理工具 ====================


class CacheManager:
    """统一的缓存管理器"""

    def __init__(self, cache_dir: Optional[Union[str, Path]] = None):
        """
        初始化缓存管理器

        Args:
            cache_dir: 缓存目录（None则使用默认目录）
        """
        if cache_dir is None:
            cache_dir = Path.home() / ".yolov8" / "cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, Any] = {}

    def clear_cache(self, key: Optional[str] = None) -> bool:
        """
        清除缓存

        Args:
            key: 缓存键（None则清除所有缓存）

        Returns:
            是否成功
        """
        try:
            if key is None:
                # 清除所有缓存
                self._cache.clear()
                # 清除文件缓存
                if self.cache_dir.exists():
                    for item in self.cache_dir.iterdir():
                        if item.is_file():
                            item.unlink()
                        elif item.is_dir():
                            shutil.rmtree(item)
                logger.info("所有缓存已清除")
            else:
                # 清除指定缓存
                if key in self._cache:
                    del self._cache[key]
                cache_file = self.cache_dir / f"{key}.cache"
                if cache_file.exists():
                    cache_file.unlink()
                logger.info(f"缓存已清除: {key}")
            return True
        except Exception as e:
            logger.error(f"清除缓存失败: {e}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """获取缓存值"""
        return self._cache.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """设置缓存值"""
        self._cache[key] = value


# ==================== 装饰器工具 ====================


def with_logger(logger_param: str = "logger"):
    """
    装饰器：为类方法自动注入logger

    Usage:
        @with_logger()
        class MyClass:
            def __init__(self, logger=None):
                self.logger = logger or get_logger(__name__)
    """

    def decorator(cls):
        original_init = cls.__init__

        @wraps(original_init)
        def new_init(self, *args, **kwargs):
            # 如果logger未提供，自动创建
            if logger_param not in kwargs and logger_param not in args:
                try:
                    from yolov8.utils.common.standardized_logger import get_logger

                    kwargs[logger_param] = get_logger(cls.__name__)
                except ImportError:
                    import logging

                    kwargs[logger_param] = logging.getLogger(cls.__name__)

            original_init(self, *args, **kwargs)

        cls.__init__ = new_init
        return cls

    return decorator


# ==================== 配置工具 ====================


def safe_get_config(config: Any, key: str, default: Any = None) -> Any:
    """
    安全获取配置值

    Args:
        config: 配置对象（支持get方法或字典）
        key: 配置键
        default: 默认值

    Returns:
        配置值或默认值
    """
    try:
        if hasattr(config, "get"):
            return config.get(key, default=default)
        elif isinstance(config, dict):
            return config.get(key, default)
        else:
            return default
    except Exception:
        return default


# ==================== 导出 ====================

__all__ = [
    # 文件操作
    "get_dir_size",
    "format_size",
    "archive_assets",
    # 缓存管理
    "CacheManager",
    # 装饰器
    "with_logger",
    # 配置工具
    "safe_get_config",
]
