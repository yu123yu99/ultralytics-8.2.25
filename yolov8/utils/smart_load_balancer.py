#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能负载均衡器模块
为多GPU训练提供智能负载均衡策略
"""

import logging
import math
import threading
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from collections import deque


@dataclass
class GPULoadInfo:
    """GPU负载信息"""

    gpu_id: int
    utilization: float  # 0-100
    memory_used_mb: float
    memory_total_mb: float
    temperature: Optional[float] = None
    power_watts: Optional[float] = None
    performance_score: float = 0.0  # 综合性能评分


class SmartLoadBalancer:
    """
    智能负载均衡器
    为多GPU训练提供智能负载分配
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化负载均衡器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        # GPU负载历史
        self.gpu_load_history: Dict[int, deque] = {}
        self.gpu_performance_history: Dict[int, deque] = {}
        self._lock = threading.RLock()

        # 负载均衡策略
        self.strategy = "performance_based"  # 'round_robin', 'least_loaded', 'performance_based'

        # 统计信息
        self._total_assignments = 0
        self._load_balance_adjustments = 0

    def update_gpu_load(self, gpu_id: int, load_info: GPULoadInfo):
        """
        更新GPU负载信息

        Args:
            gpu_id: GPU ID
            load_info: 负载信息
        """
        with self._lock:
            load_history = self.gpu_load_history.setdefault(gpu_id, deque(maxlen=100))
            performance_history = self.gpu_performance_history.setdefault(
                gpu_id, deque(maxlen=100)
            )
            load_history.append(load_info)
            performance_history.append(load_info.performance_score)

    def calculate_performance_score(self, load_info: GPULoadInfo) -> float:
        """
        计算GPU性能评分

        Args:
            load_info: 负载信息

        Returns:
            性能评分（0-1，越高越好）
        """
        # 综合多个因素计算性能评分
        score = 1.0

        # 内存使用率（越低越好）
        memory_ratio = load_info.memory_used_mb / max(load_info.memory_total_mb, 1)
        score *= 1.0 - memory_ratio * 0.3  # 内存使用影响30%

        # 利用率（适中最好，过高或过低都不好）
        utilization = load_info.utilization / 100.0
        if utilization < 0.5:
            score *= 0.8  # 利用率太低，惩罚
        elif utilization > 0.95:
            score *= 0.7  # 利用率太高，惩罚

        # 温度（如果可用）
        if load_info.temperature is not None:
            if load_info.temperature > 80:
                score *= 0.8  # 温度过高，惩罚
            elif load_info.temperature > 70:
                score *= 0.9

        # 功耗（如果可用）
        if load_info.power_watts is not None:
            # 简化：功耗越高，评分略降
            if load_info.power_watts > 200:
                score *= 0.95

        return max(0.0, min(1.0, score))

    def select_best_gpu(self, available_gpus: List[int], batch_size: Optional[int] = None) -> int:
        """
        选择最佳GPU

        Args:
            available_gpus: 可用GPU列表
            batch_size: 批次大小（可选，用于计算所需资源）

        Returns:
            选中的GPU ID
        """
        if not available_gpus:
            raise ValueError("没有可用的GPU")

        with self._lock:
            self._total_assignments += 1
            assignment_number = self._total_assignments
            load_histories = {
                gpu_id: list(self.gpu_load_history.get(gpu_id, ()))
                for gpu_id in available_gpus
            }
            performance_histories = {
                gpu_id: list(self.gpu_performance_history.get(gpu_id, ()))
                for gpu_id in available_gpus
            }

        if len(available_gpus) == 1:
            return available_gpus[0]

        if self.strategy == "round_robin":
            # 轮询策略
            return available_gpus[(assignment_number - 1) % len(available_gpus)]

        elif self.strategy == "least_loaded":
            # 选择负载最低的GPU
            best_gpu = available_gpus[0]
            min_load = float("inf")

            for gpu_id in available_gpus:
                history = load_histories[gpu_id]
                if history:
                    latest_load = history[-1]
                    total_load = latest_load.utilization + (
                        latest_load.memory_used_mb
                        / max(latest_load.memory_total_mb, 1)
                        * 100
                    )
                    if total_load < min_load:
                        min_load = total_load
                        best_gpu = gpu_id

            return best_gpu

        elif self.strategy == "performance_based":
            # 基于性能评分选择
            best_gpu = available_gpus[0]
            best_score = -1.0

            for gpu_id in available_gpus:
                history = performance_histories[gpu_id]
                if history:
                    # 使用最近的平均性能评分
                    recent_scores = history[-10:]
                    avg_score = sum(recent_scores) / len(recent_scores)

                    if avg_score > best_score:
                        best_score = avg_score
                        best_gpu = gpu_id

            return best_gpu

        else:
            # 默认返回第一个
            return available_gpus[0]

    def distribute_batch_sizes(self, total_batch_size: int, available_gpus: List[int]) -> Dict[int, int]:
        """
        分配批次大小到各个GPU（智能负载均衡）

        Args:
            total_batch_size: 总批次大小
            available_gpus: 可用GPU列表

        Returns:
            GPU ID到批次大小的映射
        """
        if not available_gpus:
            return {}

        if total_batch_size < 0:
            raise ValueError("total_batch_size must be non-negative")

        if len(available_gpus) == 1:
            return {available_gpus[0]: total_batch_size}

        with self._lock:
            performance_histories = {
                gpu_id: list(self.gpu_performance_history.get(gpu_id, ()))
                for gpu_id in available_gpus
            }

        gpu_scores = {}
        for gpu_id in available_gpus:
            recent_scores = performance_histories[gpu_id][-10:]
            avg_score = (
                sum(recent_scores) / len(recent_scores) if recent_scores else 1.0
            )
            gpu_scores[gpu_id] = (
                avg_score if math.isfinite(avg_score) and avg_score > 0 else 0.0
            )

        total_score = sum(gpu_scores.values())
        if total_score == 0:
            gpu_scores = dict.fromkeys(available_gpus, 1.0)
            total_score = float(len(available_gpus))

        exact_allocations = {
            gpu_id: total_batch_size * gpu_scores[gpu_id] / total_score
            for gpu_id in available_gpus
        }
        batch_distribution = {
            gpu_id: int(exact_allocations[gpu_id]) for gpu_id in available_gpus
        }
        remaining = total_batch_size - sum(batch_distribution.values())
        allocation_order = sorted(
            enumerate(available_gpus),
            key=lambda item: (-(exact_allocations[item[1]] % 1), item[0]),
        )
        for _, gpu_id in allocation_order[:remaining]:
            batch_distribution[gpu_id] += 1

        with self._lock:
            self._load_balance_adjustments += 1

        if self.logger:
            self.logger.debug(
                f"批次大小分配: {batch_distribution} " f"(总批次: {total_batch_size}, GPU性能评分: {gpu_scores})"
            )

        return batch_distribution

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        with self._lock:
            return {
                "total_assignments": self._total_assignments,
                "load_balance_adjustments": self._load_balance_adjustments,
                "strategy": self.strategy,
                "monitored_gpus": len(self.gpu_load_history),
            }


def create_smart_load_balancer(logger: Optional[logging.Logger] = None) -> SmartLoadBalancer:
    """
    创建智能负载均衡器实例

    Args:
        logger: 日志记录器

    Returns:
        SmartLoadBalancer实例
    """
    return SmartLoadBalancer(logger)
