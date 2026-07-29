#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能优化工具
提供常用的性能优化函数和装饰器
"""

import functools
import time
from typing import Callable, Any, Optional, List
from collections import OrderedDict
import logging

try:
    from yolov8.utils.common.standardized_logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


# ==================== 缓存装饰器 ====================


def lru_cache_with_ttl(maxsize: int = 128, ttl: float = 3600.0):
    """
    带TTL的LRU缓存装饰器

    Args:
        maxsize: 缓存最大大小
        ttl: 缓存过期时间（秒）

    Example:
        @lru_cache_with_ttl(maxsize=256, ttl=1800)
        def expensive_function(x):
            # 计算结果会被缓存30分钟
            return complex_calculation(x)
    """

    def decorator(func: Callable) -> Callable:
        cache = OrderedDict()
        cache_times = {}

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # 创建缓存键
            key = str(args) + str(sorted(kwargs.items()))

            # 检查缓存
            current_time = time.time()
            if key in cache:
                if current_time - cache_times[key] < ttl:
                    # 缓存命中，更新顺序
                    cache.move_to_end(key)
                    return cache[key]
                else:
                    # 缓存过期，删除
                    del cache[key]
                    del cache_times[key]

            # 计算新值
            result = func(*args, **kwargs)

            # 添加到缓存
            cache[key] = result
            cache_times[key] = current_time

            # 限制缓存大小
            if len(cache) > maxsize:
                oldest_key = next(iter(cache))
                del cache[oldest_key]
                del cache_times[oldest_key]

            return result

        wrapper.cache_clear = lambda: (cache.clear(), cache_times.clear())
        wrapper.cache_info = lambda: {
            "hits": 0,  # 简化版本，不统计命中率
            "misses": len(cache),
            "maxsize": maxsize,
            "currsize": len(cache),
        }

        return wrapper

    return decorator


# ==================== 性能监控装饰器 ====================


def performance_monitor(threshold_ms: float = 1000.0):
    """
    性能监控装饰器

    Args:
        threshold_ms: 警告阈值（毫秒），超过此时间会记录警告

    Example:
        @performance_monitor(threshold_ms=500)
        def slow_function():
            # 如果执行时间超过500ms，会记录警告
            time.sleep(0.6)
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed_ms = (time.time() - start_time) * 1000

                if elapsed_ms > threshold_ms:
                    logger.warning(f"{func.__name__} 执行时间: {elapsed_ms:.2f}ms " f"(超过阈值 {threshold_ms}ms)")
                else:
                    logger.debug(f"{func.__name__} 执行时间: {elapsed_ms:.2f}ms")

                return result
            except Exception as e:
                elapsed_ms = (time.time() - start_time) * 1000
                logger.error(f"{func.__name__} 执行失败 (耗时 {elapsed_ms:.2f}ms): {e}")
                raise

        return wrapper

    return decorator


# ==================== 批量处理优化 ====================


def batch_process(
    items: List[Any], process_func: Callable, batch_size: int = 32, clear_cache_every: Optional[int] = None
) -> List[Any]:
    """
    批量处理优化函数

    Args:
        items: 待处理项目列表
        process_func: 处理函数
        batch_size: 批次大小
        clear_cache_every: 每处理多少批次清理一次缓存

    Returns:
        处理结果列表
    """
    results = []
    total = len(items)

    logger.info(f"开始批量处理 {total} 个项目，批次大小: {batch_size}")

    for i in range(0, total, batch_size):
        batch = items[i : i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size

        logger.debug(f"处理批次 {batch_num}/{total_batches}")

        # 处理批次
        batch_results = [process_func(item) for item in batch]
        results.extend(batch_results)

        # 定期清理缓存
        if clear_cache_every and batch_num % clear_cache_every == 0:
            try:
                from yolov8.utils.common.performance_utils import MemoryManager

                MemoryManager.clear_cache()
            except ImportError:
                import gc

                gc.collect()

    logger.info(f"✓ 批量处理完成，共处理 {len(results)} 个项目")
    return results


# ==================== 字符串优化 ====================


def join_strings(strings: List[str], separator: str = "") -> str:
    """
    优化的字符串拼接函数

    Args:
        strings: 字符串列表
        separator: 分隔符

    Returns:
        拼接后的字符串

    Example:
        # 替代低效的 += 操作
        result = join_strings(['a', 'b', 'c'], separator='\n')
    """
    return separator.join(strings)


# ==================== 数据结构优化 ====================


class FastLookup:
    """
    快速查找数据结构
    自动选择最优的数据结构（set或dict）
    """

    def __init__(self, items: Optional[List[Any]] = None):
        """
        初始化快速查找结构

        Args:
            items: 初始项目列表
        """
        self._set = set(items) if items else set()
        self._list = list(items) if items else []
        self._use_set = True

    def add(self, item: Any):
        """添加项目"""
        if self._use_set:
            self._set.add(item)
        self._list.append(item)

    def __contains__(self, item: Any) -> bool:
        """检查是否包含项目"""
        if self._use_set:
            return item in self._set
        else:
            return item in self._list

    def optimize(self):
        """优化数据结构（如果列表很大，切换到set）"""
        if len(self._list) > 100 and not self._use_set:
            self._set = set(self._list)
            self._use_set = True
            logger.debug("FastLookup 已优化为使用 set")


# ==================== 导出 ====================

__all__ = [
    "lru_cache_with_ttl",
    "performance_monitor",
    "batch_process",
    "join_strings",
    "FastLookup",
]
