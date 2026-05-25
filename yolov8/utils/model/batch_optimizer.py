#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量处理优化器
提供智能批量大小调整、GPU内存管理和批量处理优化
"""

import torch
import gc
from typing import List, Optional, Callable, Any, Dict
from dataclasses import dataclass
import time
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


@dataclass
class BatchConfig:
    """批量处理配置"""

    initial_batch_size: int = 16
    min_batch_size: int = 1
    max_batch_size: int = 128
    memory_threshold: float = 0.9  # GPU内存使用阈值
    auto_adjust: bool = True
    warmup_iterations: int = 3  # 预热迭代次数


class BatchOptimizer:
    """
    批量处理优化器
    自动调整批量大小以优化性能和内存使用
    """

    def __init__(self, device: Optional[torch.device] = None, config: Optional[BatchConfig] = None):
        """
        初始化批量优化器

        Args:
            device: PyTorch设备
            config: 批量配置
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config or BatchConfig()
        self.current_batch_size = self.config.initial_batch_size
        self.performance_history: List[float] = []
        self.memory_history: List[float] = []
        self.iteration_count = 0

    def get_optimal_batch_size(self, model: Any, sample_input: Any, max_iterations: int = 10) -> int:
        """
        自动寻找最优批量大小

        Args:
            model: 模型对象
            sample_input: 样本输入
            max_iterations: 最大迭代次数

        Returns:
            最优批量大小
        """
        logger.info("开始自动调整批量大小...")

        best_batch_size = self.config.min_batch_size
        best_throughput = 0.0

        # 从最小批量开始测试
        test_batch_size = self.config.min_batch_size

        while test_batch_size <= self.config.max_batch_size and self.iteration_count < max_iterations:
            try:
                # 清理GPU内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()

                # 测试当前批量大小
                throughput = self._test_batch_size(model, sample_input, test_batch_size)

                if throughput > best_throughput:
                    best_throughput = throughput
                    best_batch_size = test_batch_size

                # 检查内存使用
                if torch.cuda.is_available():
                    memory_used = torch.cuda.memory_allocated(self.device) / torch.cuda.max_memory_allocated(
                        self.device
                    )
                    if memory_used > self.config.memory_threshold:
                        logger.warning(f"批量大小 {test_batch_size} 内存使用过高 ({memory_used:.2%})，停止测试")
                        break

                # 逐步增加批量大小
                test_batch_size = min(test_batch_size * 2, self.config.max_batch_size)
                self.iteration_count += 1

            except RuntimeError as e:
                if "out of memory" in str(e):
                    logger.warning(f"批量大小 {test_batch_size} 超出内存限制")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                else:
                    raise

        self.current_batch_size = best_batch_size
        logger.info(f"最优批量大小: {best_batch_size}, 吞吐量: {best_throughput:.2f} samples/s")
        return best_batch_size

    def _test_batch_size(self, model: Any, sample_input: Any, batch_size: int) -> float:
        """
        测试特定批量大小的性能

        Args:
            model: 模型对象
            sample_input: 样本输入
            batch_size: 批量大小

        Returns:
            吞吐量 (samples/s)
        """
        # 准备批量输入
        if isinstance(sample_input, torch.Tensor):
            batch_input = sample_input.repeat(batch_size, *([1] * (sample_input.dim() - 1)))
        else:
            batch_input = [sample_input] * batch_size

        # 预热
        for _ in range(self.config.warmup_iterations):
            try:
                if hasattr(model, "predict"):
                    _ = model.predict(batch_input)
                elif hasattr(model, "__call__"):
                    _ = model(batch_input)
                else:
                    break
            except Exception as e:
                # 预热过程中的错误不影响主流程，记录调试日志后退出预热
                logger.debug(f"预热过程中发生错误: {e}")
                break

        # 测试性能
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        start_time = time.time()
        num_iterations = 5

        for _ in range(num_iterations):
            try:
                if hasattr(model, "predict"):
                    _ = model.predict(batch_input)
                elif hasattr(model, "__call__"):
                    _ = model(batch_input)
            except Exception as e:
                logger.error(f"测试批量大小 {batch_size} 时出错: {e}")
                return 0.0

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        elapsed_time = time.time() - start_time
        throughput = (batch_size * num_iterations) / elapsed_time if elapsed_time > 0 else 0.0

        return throughput

    def adjust_batch_size_dynamically(self, current_memory_usage: float, current_throughput: float) -> int:
        """
        根据当前性能动态调整批量大小

        Args:
            current_memory_usage: 当前内存使用率 (0-1)
            current_throughput: 当前吞吐量

        Returns:
            调整后的批量大小
        """
        if not self.config.auto_adjust:
            return self.current_batch_size

        # 记录历史
        self.memory_history.append(current_memory_usage)
        self.performance_history.append(current_throughput)

        # 如果内存使用过高，减小批量大小
        if current_memory_usage > self.config.memory_threshold:
            new_batch_size = max(int(self.current_batch_size * 0.8), self.config.min_batch_size)
            if new_batch_size < self.current_batch_size:
                logger.info(
                    f"内存使用过高 ({current_memory_usage:.2%})，减小批量大小: {self.current_batch_size} -> {new_batch_size}"
                )
                self.current_batch_size = new_batch_size

        # 如果内存使用较低且性能稳定，尝试增加批量大小
        elif current_memory_usage < self.config.memory_threshold * 0.7:
            if len(self.performance_history) >= 3:
                # 检查性能是否稳定
                recent_performance = self.performance_history[-3:]
                if all(abs(p - recent_performance[0]) / recent_performance[0] < 0.1 for p in recent_performance):
                    new_batch_size = min(int(self.current_batch_size * 1.2), self.config.max_batch_size)
                    if new_batch_size > self.current_batch_size:
                        logger.info(
                            f"内存充足且性能稳定，尝试增加批量大小: {self.current_batch_size} -> {new_batch_size}"
                        )
                        self.current_batch_size = new_batch_size

        return self.current_batch_size

    def optimize_batch_processing(
        self, items: List[Any], process_func: Callable[[List[Any]], Any], batch_size: Optional[int] = None
    ) -> List[Any]:
        """
        优化批量处理

        Args:
            items: 要处理的项列表
            process_func: 处理函数
            batch_size: 批量大小（None则使用当前最优值）

        Returns:
            处理结果列表
        """
        if batch_size is None:
            batch_size = self.current_batch_size

        results = []
        total_items = len(items)

        logger.info(f"开始批量处理 {total_items} 个项目，批量大小: {batch_size}")

        for i in range(0, total_items, batch_size):
            batch = items[i : i + batch_size]

            try:
                # 处理批量
                batch_results = process_func(batch)

                # 如果是单个结果，转换为列表
                if not isinstance(batch_results, list):
                    batch_results = [batch_results]

                results.extend(batch_results)

                # 动态调整批量大小
                if self.config.auto_adjust and torch.cuda.is_available():
                    memory_usage = torch.cuda.memory_allocated(self.device) / torch.cuda.max_memory_allocated(
                        self.device
                    )
                    throughput = len(batch) / (time.time() - time.time())  # 简化计算
                    self.adjust_batch_size_dynamically(memory_usage, throughput)
                    batch_size = self.current_batch_size

            except RuntimeError as e:
                if "out of memory" in str(e):
                    logger.warning(f"批量处理时内存不足，减小批量大小并重试")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # 减小批量大小并重试
                    batch_size = max(int(batch_size * 0.5), self.config.min_batch_size)
                    self.current_batch_size = batch_size

                    # 重试当前批量
                    try:
                        batch_results = process_func(batch[:batch_size])
                        if not isinstance(batch_results, list):
                            batch_results = [batch_results]
                        results.extend(batch_results)
                    except Exception as retry_e:
                        logger.error(f"重试失败: {retry_e}")
                        # 如果还是失败，跳过这个批量
                        continue
                else:
                    raise

        logger.info(f"批量处理完成，共处理 {len(results)} 个项目")
        return results

    def get_memory_stats(self) -> Dict[str, float]:
        """
        获取内存统计信息

        Returns:
            内存统计字典
        """
        stats = {}

        if torch.cuda.is_available():
            stats["allocated"] = torch.cuda.memory_allocated(self.device) / 1024**3  # GB
            stats["reserved"] = torch.cuda.memory_reserved(self.device) / 1024**3  # GB
            stats["max_allocated"] = torch.cuda.max_memory_allocated(self.device) / 1024**3  # GB
            stats["usage_ratio"] = stats["allocated"] / stats["max_allocated"] if stats["max_allocated"] > 0 else 0.0

        return stats

    def reset(self):
        """重置优化器状态"""
        self.current_batch_size = self.config.initial_batch_size
        self.performance_history.clear()
        self.memory_history.clear()
        self.iteration_count = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
