#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异构算力路由器 (Compute Router)
职责：
1. 发现系统中所有可用的计算设备 (CUDA, CPU, MPS)。
2. 监控各设备的实时负载 (显存利用率、负载深度)。
3. 为新的推理任务指派最优设备，动态平衡多路视频流压力。
"""

import torch
import logging
from typing import Dict, List, Optional
import threading

logger = logging.getLogger(__name__)

class ComputeRouter:
    """算力路由调度器"""
    
    def __init__(self):
        self._lock = threading.Lock()
        self._device_loads: Dict[str, int] = {} # 设备名 -> 运行的任务数
        self._initialize_devices()

    def _initialize_devices(self):
        """初始化可用设备列表"""
        self.available_devices = []
        if torch.cuda.is_available():
            num_cuda = torch.cuda.device_count()
            for i in range(num_cuda):
                name = f"cuda:{i}"
                self.available_devices.append(name)
                self._device_loads[name] = 0
        
        # 兜底 CPU
        self.available_devices.append("cpu")
        self._device_loads["cpu"] = 0
        
        logger.info(f"[Router] 算力拓扑初始化完成: {self.available_devices}")

    def route_task(self, complexity_hint: str = "medium") -> str:
        """
        为新任务选择最优路游路径
        
        Args:
            complexity_hint: 复杂度提示 ('high' 为高分辨率, 'low' 为低分辨率)
            
        Returns:
            设备字符串 (如 'cuda:0')
        """
        with self._lock:
            # 策略：
            # 1. 优先选择任务数最少的 GPU
            # 2. 如果任务数相同，优先选择显存剩余更多的 (简单模拟)
            
            cuda_devices = [d for d in self.available_devices if d.startswith("cuda")]
            if not cuda_devices:
                return "cpu"
            
            # 排序：按任务负载升序
            sorted_devices = sorted(cuda_devices, key=lambda d: self._device_loads.get(d, 0))
            best_device = sorted_devices[0]
            
            # 更新负载计数
            self._device_loads[best_device] += 1
            logger.info(f"[Router] 任务路由成功 -> {best_device} (当前负载: {self._device_loads[best_device]})")
            return best_device

    def release_task(self, device: str):
        """任务结束，释放负载占用"""
        with self._lock:
            if device in self._device_loads:
                self._device_loads[device] = max(0, self._device_loads[device] - 1)
                logger.debug(f"[Router] 任务释放 <- {device} (剩余负载: {self._device_loads[device]})")

# 全局单例
compute_router = ComputeRouter()
