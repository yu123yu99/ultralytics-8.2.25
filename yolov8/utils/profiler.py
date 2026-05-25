#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能分析工具
用于分析代码性能瓶颈
"""

import time
import cProfile
import pstats
import io
import functools
from typing import Callable, Optional
import logging

logger = logging.getLogger(__name__)


class Profiler:
    """性能分析器"""

    def __init__(self, name: str = "profiler"):
        """
        初始化性能分析器

        Args:
            name: 分析器名称
        """
        self.name = name
        self.profiler = cProfile.Profile()
        self.stats = None

    def start(self):
        """开始分析"""
        self.profiler.enable()

    def stop(self):
        """停止分析"""
        self.profiler.disable()

    def get_stats(self, sort_by: str = "cumulative", top_n: int = 20) -> str:
        """
        获取统计信息

        Args:
            sort_by: 排序方式 ('cumulative', 'time', 'calls')
            top_n: 显示前 N 个结果

        Returns:
            统计信息字符串
        """
        stream = io.StringIO()
        stats = pstats.Stats(self.profiler, stream=stream)
        stats.sort_stats(sort_by)
        stats.print_stats(top_n)

        self.stats = stream.getvalue()
        return self.stats

    def print_stats(self, sort_by: str = "cumulative", top_n: int = 20):
        """
        打印统计信息

        Args:
            sort_by: 排序方式
            top_n: 显示前 N 个结果
        """
        stats_str = self.get_stats(sort_by, top_n)
        print(f"\n{'='*60}")
        print(f"性能分析报告: {self.name}")
        print(f"{'='*60}")
        print(stats_str)

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop()


def profile(sort_by: str = "cumulative", top_n: int = 20):
    """
    性能分析装饰器

    Args:
        sort_by: 排序方式
        top_n: 显示前 N 个结果

    Returns:
        装饰器函数
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            profiler = Profiler(name=func.__name__)

            with profiler:
                result = func(*args, **kwargs)

            profiler.print_stats(sort_by, top_n)

            return result

        return wrapper

    return decorator


class TimeProfiler:
    """时间分析器"""

    def __init__(self, name: str = "timer"):
        """
        初始化时间分析器

        Args:
            name: 分析器名称
        """
        self.name = name
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def start(self):
        """开始计时"""
        self.start_time = time.time()

    def stop(self) -> float:
        """
        停止计时

        Returns:
            耗时（秒）
        """
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time
        return self.elapsed

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        elapsed = self.stop()
        logger.info(f"{self.name} 耗时: {elapsed*1000:.2f}ms")


def timeit(func: Callable) -> Callable:
    """
    计时装饰器

    Args:
        func: 要装饰的函数

    Returns:
        装饰后的函数
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time

        logger.info(f"{func.__name__} 耗时: {elapsed*1000:.2f}ms")

        return result

    return wrapper


class MemoryProfiler:
    """内存分析器"""

    def __init__(self, name: str = "memory"):
        """
        初始化内存分析器

        Args:
            name: 分析器名称
        """
        self.name = name
        self.start_memory = None
        self.end_memory = None
        self.memory_increase = None

        try:
            import psutil

            self.process = psutil.Process()
            self.available = True
        except ImportError:
            logger.warning("psutil 未安装，内存分析不可用")
            self.available = False

    def start(self):
        """开始监控"""
        if self.available:
            self.start_memory = self.process.memory_info().rss / 1024 / 1024

    def stop(self) -> Optional[float]:
        """
        停止监控

        Returns:
            内存增长（MB）
        """
        if self.available:
            self.end_memory = self.process.memory_info().rss / 1024 / 1024
            self.memory_increase = self.end_memory - self.start_memory
            return self.memory_increase
        return None

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        increase = self.stop()
        if increase is not None:
            logger.info(
                f"{self.name} 内存: "
                f"初始 {self.start_memory:.2f}MB, "
                f"最终 {self.end_memory:.2f}MB, "
                f"增长 {increase:.2f}MB"
            )


class ComprehensiveProfiler:
    """综合分析器"""

    def __init__(self, name: str = "comprehensive"):
        """
        初始化综合分析器

        Args:
            name: 分析器名称
        """
        self.name = name
        self.time_profiler = TimeProfiler(name)
        self.memory_profiler = MemoryProfiler(name)
        self.profiler = Profiler(name)

    def start(self):
        """开始分析"""
        self.time_profiler.start()
        self.memory_profiler.start()
        self.profiler.start()

    def stop(self):
        """停止分析"""
        self.profiler.stop()
        self.memory_profiler.stop()
        self.time_profiler.stop()

    def print_report(self, sort_by: str = "cumulative", top_n: int = 10):
        """
        打印综合报告

        Args:
            sort_by: 排序方式
            top_n: 显示前 N 个结果
        """
        print(f"\n{'='*60}")
        print(f"综合性能分析报告: {self.name}")
        print(f"{'='*60}")

        # 时间统计
        print(f"\n⏱️  总耗时: {self.time_profiler.elapsed*1000:.2f}ms")

        # 内存统计
        if self.memory_profiler.available:
            print(f"💾 内存增长: {self.memory_profiler.memory_increase:.2f}MB")

        # 详细分析
        print(f"\n📊 详细性能分析:")
        self.profiler.print_stats(sort_by, top_n)

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop()


if __name__ == "__main__":
    # 测试代码

    # 测试时间分析
    @timeit
    def slow_function():
        """慢函数"""
        time.sleep(0.1)
        return sum(range(1000000))

    # 测试性能分析
    @profile(top_n=5)
    def complex_function():
        """复杂函数"""
        result = []
        for i in range(1000):
            result.append(sum(range(i)))
        return result

    # 测试综合分析
    with ComprehensiveProfiler("测试") as profiler:
        slow_function()
        complex_function()

    profiler.print_report(top_n=5)
