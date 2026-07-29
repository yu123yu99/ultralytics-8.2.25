#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批处理优化增强
提供更高效的批处理策略
"""

import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DynamicBatchOptimizer:
    """动态批处理优化器"""
    
    def __init__(
        self,
        min_batch_size: int = 1,
        max_batch_size: int = 32,
        target_memory_mb: float = 1000.0
    ):
        """
        初始化动态批处理优化器
        
        Args:
            min_batch_size: 最小批大小
            max_batch_size: 最大批大小
            target_memory_mb: 目标内存使用（MB）
        """
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.target_memory_mb = target_memory_mb
        self.current_batch_size = min_batch_size
        self.memory_per_sample = None
    
    def estimate_batch_size(
        self,
        sample_memory_mb: Optional[float] = None
    ) -> int:
        """
        估算最优批大小
        
        Args:
            sample_memory_mb: 单个样本的内存使用（MB）
            
        Returns:
            最优批大小
        """
        if sample_memory_mb is None:
            sample_memory_mb = self.memory_per_sample or 10.0
        
        # 计算最优批大小
        optimal_batch = int(self.target_memory_mb / sample_memory_mb)
        
        # 限制在范围内
        batch_size = max(
            self.min_batch_size,
            min(optimal_batch, self.max_batch_size)
        )
        
        self.current_batch_size = batch_size
        return batch_size
    
    def update_memory_estimate(self, memory_mb: float, batch_size: int):
        """
        更新内存估算
        
        Args:
            memory_mb: 实际内存使用（MB）
            batch_size: 批大小
        """
        self.memory_per_sample = memory_mb / batch_size
    
    def split_into_batches(
        self,
        items: List,
        batch_size: Optional[int] = None
    ) -> List[List]:
        """
        将项目分割成批次
        
        Args:
            items: 项目列表
            batch_size: 批大小（None 则使用当前批大小）
            
        Returns:
            批次列表
        """
        if batch_size is None:
            batch_size = self.current_batch_size
        
        batches = []
        for i in range(0, len(items), batch_size):
            batches.append(items[i:i + batch_size])
        
        return batches


class ParallelBatchProcessor:
    """并行批处理器"""
    
    def __init__(self, num_workers: int = 4):
        """
        初始化并行批处理器
        
        Args:
            num_workers: 工作进程数
        """
        self.num_workers = num_workers
    
    def process_batches_parallel(
        self,
        batches: List[List],
        process_func,
        **kwargs
    ) -> List:
        """
        并行处理批次
        
        Args:
            batches: 批次列表
            process_func: 处理函数
            **kwargs: 传递给处理函数的参数
            
        Returns:
            处理结果列表
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # 提交所有批次
            future_to_batch = {
                executor.submit(process_func, batch, **kwargs): i
                for i, batch in enumerate(batches)
            }
            
            # 收集结果
            batch_results = [None] * len(batches)
            for future in as_completed(future_to_batch):
                batch_idx = future_to_batch[future]
                try:
                    batch_results[batch_idx] = future.result()
                except Exception as e:
                    logger.error(f"批次 {batch_idx} 处理失败: {e}")
                    batch_results[batch_idx] = []
            
            # 展平结果
            for batch_result in batch_results:
                if batch_result:
                    results.extend(batch_result)
        
        return results


class SmartBatchScheduler:
    """智能批处理调度器"""
    
    def __init__(
        self,
        initial_batch_size: int = 8,
        adaptive: bool = True
    ):
        """
        初始化智能批处理调度器
        
        Args:
            initial_batch_size: 初始批大小
            adaptive: 是否自适应调整
        """
        if initial_batch_size <= 0:
            raise ValueError("initial_batch_size must be greater than zero")
        self.batch_size = initial_batch_size
        self.adaptive = adaptive
        self.performance_history = []
    
    def schedule_batches(
        self,
        items: List,
        priority_scores: Optional[List[float]] = None
    ) -> List[Tuple[int, List]]:
        """
        调度批次
        
        Args:
            items: 项目列表
            priority_scores: 优先级分数（可选）
            
        Returns:
            (批次索引, 批次项目) 元组列表
        """
        # 如果有优先级，按优先级排序
        if priority_scores is not None:
            if len(priority_scores) != len(items):
                raise ValueError("priority_scores and items must have the same length")
            sorted_items = [
                item
                for _, item in sorted(
                    zip(priority_scores, items, strict=True),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
            ]
        else:
            sorted_items = items
        
        # 分批
        batches = []
        for i in range(0, len(sorted_items), self.batch_size):
            batch = sorted_items[i:i + self.batch_size]
            batches.append((i // self.batch_size, batch))
        
        return batches
    
    def update_performance(
        self,
        batch_size: int,
        throughput: float
    ):
        """
        更新性能历史
        
        Args:
            batch_size: 批大小
            throughput: 吞吐量（items/s）
        """
        self.performance_history.append({
            'batch_size': batch_size,
            'throughput': throughput
        })
        
        # 自适应调整
        if self.adaptive and len(self.performance_history) >= 3:
            self._adapt_batch_size()
    
    def _adapt_batch_size(self):
        """自适应调整批大小"""
        recent = self.performance_history[-3:]
        avg_throughput = np.mean([h['throughput'] for h in recent])
        
        # 如果吞吐量下降，减小批大小
        if len(self.performance_history) > 3:
            prev_avg = np.mean([
                h['throughput']
                for h in self.performance_history[-6:-3]
            ])
            
            if avg_throughput < prev_avg * 0.9:
                self.batch_size = max(1, self.batch_size // 2)
                logger.info(f"降低批大小到 {self.batch_size}")
            elif avg_throughput > prev_avg * 1.1:
                self.batch_size = min(32, self.batch_size * 2)
                logger.info(f"提高批大小到 {self.batch_size}")


class GPUBatchOptimizer:
    """GPU 批处理优化器"""
    
    def __init__(self, device: str = 'cuda'):
        """
        初始化 GPU 批处理优化器
        
        Args:
            device: 设备类型
        """
        self.device = device
        self.gpu_available = self._check_gpu()
    
    def _check_gpu(self) -> bool:
        """检查 GPU 可用性"""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def optimize_for_gpu(
        self,
        batch_size: int,
        image_size: Tuple[int, int]
    ) -> int:
        """
        为 GPU 优化批大小
        
        Args:
            batch_size: 初始批大小
            image_size: 图像大小
            
        Returns:
            优化后的批大小
        """
        if not self.gpu_available:
            return batch_size
        
        try:
            import torch
            
            # 获取 GPU 内存
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            gpu_memory_mb = gpu_memory / 1024 / 1024
            
            # 估算单个图像的内存使用
            image_memory = (
                image_size[0] * image_size[1] * 3 * 4  # RGB float32
            ) / 1024 / 1024
            
            # 计算最优批大小（使用 70% GPU 内存）
            optimal_batch = int((gpu_memory_mb * 0.7) / image_memory)
            
            return min(batch_size, optimal_batch)
            
        except Exception as e:
            logger.warning(f"GPU 优化失败: {e}")
            return batch_size


if __name__ == '__main__':
    # 测试代码
    
    # 测试动态批处理
    optimizer = DynamicBatchOptimizer(
        min_batch_size=1,
        max_batch_size=32,
        target_memory_mb=500.0
    )
    
    batch_size = optimizer.estimate_batch_size(sample_memory_mb=10.0)
    print(f"估算批大小: {batch_size}")
    
    # 测试批次分割
    items = list(range(100))
    batches = optimizer.split_into_batches(items, batch_size=10)
    print(f"分割成 {len(batches)} 个批次")
    
    # 测试智能调度
    scheduler = SmartBatchScheduler(initial_batch_size=8)
    scheduled = scheduler.schedule_batches(items)
    print(f"调度了 {len(scheduled)} 个批次")
