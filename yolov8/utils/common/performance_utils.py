#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能优化工具集
包含数据处理并行化、内存优化等功能
"""

import gc
import torch
from multiprocessing import Pool, cpu_count
from functools import partial
from typing import List, Callable, Any, Optional
import logging


class ParallelProcessor:
    """并行处理器"""

    def __init__(self, num_workers: Optional[int] = None, logger: Optional[logging.Logger] = None):
        """
        初始化并行处理器

        Args:
            num_workers: 工作进程数（默认为 CPU 核心数）
            logger: 日志记录器
        """
        self.num_workers = num_workers or cpu_count()
        self.logger = logger or logging.getLogger(__name__)

    def process_batch(self, items: List[Any], process_func: Callable, chunk_size: Optional[int] = None) -> List[Any]:
        """
        并行处理批量数据

        Args:
            items: 待处理项目列表
            process_func: 处理函数
            chunk_size: 分块大小

        Returns:
            处理结果列表
        """
        self.logger.info(f"开始并行处理 {len(items)} 个项目，使用 {self.num_workers} 个进程")

        try:
            with Pool(self.num_workers) as pool:
                if chunk_size:
                    results = pool.map(process_func, items, chunksize=chunk_size)
                else:
                    results = pool.map(process_func, items)

            self.logger.info("✓ 并行处理完成")
            return results

        except Exception as e:
            self.logger.error(f"并行处理失败: {e}")
            raise

    def process_images(self, image_paths: List[str], process_func: Callable, **kwargs) -> List[Any]:
        """
        并行处理图像

        Args:
            image_paths: 图像路径列表
            process_func: 处理函数
            **kwargs: 传递给处理函数的额外参数

        Returns:
            处理结果列表
        """
        # 创建带参数的处理函数
        func_with_args = partial(process_func, **kwargs)

        return self.process_batch(image_paths, func_with_args)


class MemoryManager:
    """内存管理器"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化内存管理器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

    @staticmethod
    @staticmethod
    def clear_cache():
        """清理缓存（使用统一工具函数）"""
        # ✅ 代码迁移：使用 common_utils.CacheManager
        try:
            from yolov8.utils.common_utils import CacheManager

            cache_manager = CacheManager()
            cache_manager.clear_cache()
        except ImportError:
            # 回退实现
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get_memory_usage(self) -> dict:
        """
        获取内存使用情况

        Returns:
            内存使用信息字典
        """
        import psutil

        process = psutil.Process()
        mem_info = process.memory_info()

        usage = {
            "rss_mb": mem_info.rss / 1024 / 1024,  # 物理内存
            "vms_mb": mem_info.vms / 1024 / 1024,  # 虚拟内存
        }

        if torch.cuda.is_available():
            usage["gpu_allocated_mb"] = torch.cuda.memory_allocated() / 1024 / 1024
            usage["gpu_reserved_mb"] = torch.cuda.memory_reserved() / 1024 / 1024

        return usage

    def log_memory_usage(self, prefix: str = ""):
        """记录内存使用情况"""
        usage = self.get_memory_usage()

        self.logger.info(f"{prefix}内存使用:")
        self.logger.info(f"  物理内存: {usage['rss_mb']:.2f} MB")
        self.logger.info(f"  虚拟内存: {usage['vms_mb']:.2f} MB")

        if "gpu_allocated_mb" in usage:
            self.logger.info(f"  GPU 已分配: {usage['gpu_allocated_mb']:.2f} MB")
            self.logger.info(f"  GPU 已保留: {usage['gpu_reserved_mb']:.2f} MB")

    def optimize_memory(self):
        """优化内存使用"""
        self.logger.info("开始内存优化...")

        before = self.get_memory_usage()

        # 清理缓存
        self.clear_cache()

        after = self.get_memory_usage()

        freed_mb = before["rss_mb"] - after["rss_mb"]
        self.logger.info(f"✓ 释放了 {freed_mb:.2f} MB 内存")


class BatchProcessor:
    """批处理器（用于大数据集）"""

    def __init__(self, batch_size: int = 32, num_workers: int = 4, logger: Optional[logging.Logger] = None):
        """
        初始化批处理器

        Args:
            batch_size: 批次大小
            num_workers: 工作进程数
            logger: 日志记录器
        """
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.logger = logger or logging.getLogger(__name__)
        self.memory_manager = MemoryManager(logger)

    def process_in_batches(self, items: List[Any], process_func: Callable, clear_cache_every: int = 10) -> List[Any]:
        """
        分批处理数据

        Args:
            items: 待处理项目列表
            process_func: 处理函数
            clear_cache_every: 每处理多少批次清理一次缓存

        Returns:
            处理结果列表
        """
        total = len(items)
        results = []

        self.logger.info(f"开始分批处理 {total} 个项目，批次大小: {self.batch_size}")

        for i in range(0, total, self.batch_size):
            batch = items[i : i + self.batch_size]
            batch_num = i // self.batch_size + 1

            self.logger.info(f"处理批次 {batch_num}/{(total + self.batch_size - 1) // self.batch_size}")

            # 处理批次
            batch_results = [process_func(item) for item in batch]
            results.extend(batch_results)

            # 定期清理缓存
            if batch_num % clear_cache_every == 0:
                self.memory_manager.clear_cache()
                self.memory_manager.log_memory_usage(f"批次 {batch_num} 后 ")

        self.logger.info("✓ 分批处理完成")
        return results


class ProgressiveLoader:
    """渐进式加载器（用于 GUI）"""

    def __init__(self, cache_size: int = 100, logger: Optional[logging.Logger] = None):
        """
        初始化渐进式加载器

        Args:
            cache_size: 缓存大小
            logger: 日志记录器
        """
        self.cache_size = cache_size
        self.cache = {}
        self.logger = logger or logging.getLogger(__name__)

    def get_item(self, index: int, items: List[Any], load_func: Callable) -> Any:
        """
        获取项目（带缓存）

        Args:
            index: 索引
            items: 项目列表
            load_func: 加载函数

        Returns:
            加载的项目
        """
        # 检查缓存
        if index in self.cache:
            return self.cache[index]

        # 加载项目
        item = load_func(items[index])

        # 添加到缓存
        self.cache[index] = item

        # 清理旧缓存
        if len(self.cache) > self.cache_size:
            # 删除最旧的项目
            oldest_key = min(self.cache.keys())
            del self.cache[oldest_key]

        return item

    def preload_range(self, start: int, end: int, items: List[Any], load_func: Callable):
        """
        预加载范围内的项目

        Args:
            start: 起始索引
            end: 结束索引
            items: 项目列表
            load_func: 加载函数
        """
        for i in range(start, min(end, len(items))):
            if i not in self.cache:
                self.get_item(i, items, load_func)

    def clear_cache(self):
        """清理缓存"""
        self.cache.clear()
        gc.collect()


# 使用示例
def example_usage():
    """使用示例"""
    import logging

    # 配置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # 1. 并行处理示例
    def process_image(image_path):
        # 模拟图像处理
        import time

        time.sleep(0.1)
        return f"Processed: {image_path}"

    processor = ParallelProcessor(num_workers=4, logger=logger)
    image_paths = [f"image_{i}.jpg" for i in range(100)]
    results = processor.process_images(image_paths, process_image)

    # 2. 内存管理示例
    memory_manager = MemoryManager(logger=logger)
    memory_manager.log_memory_usage("初始 ")

    # 执行一些操作
    large_tensor = torch.randn(1000, 1000, 1000)
    memory_manager.log_memory_usage("分配后 ")

    # 优化内存
    del large_tensor
    memory_manager.optimize_memory()
    memory_manager.log_memory_usage("优化后 ")

    # 3. 批处理示例
    batch_processor = BatchProcessor(batch_size=32, logger=logger)
    items = list(range(1000))
    results = batch_processor.process_in_batches(items, lambda x: x * 2)

    logger.info(f"处理了 {len(results)} 个项目")


if __name__ == "__main__":
    example_usage()
