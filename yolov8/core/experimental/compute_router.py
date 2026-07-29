#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异构算力路由器 (Compute Router)
职责：
1. 发现系统中所有可用的计算设备 (CUDA, CPU, MPS)。
2. 监控各设备的实时负载 (显存利用率、负载深度)。
3. 为新的推理任务指派最优设备，动态平衡多路视频流压力。
"""

import logging
import math
from typing import Any, Dict, List
import threading

logger = logging.getLogger(__name__)

try:
    import torch
except Exception:  # pragma: no cover - used when torch is unavailable at import
    torch = None


def _non_negative_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(0, int(number))


def _detect_cuda_devices(torch_module: Any = None) -> List[str]:
    torch_module = torch if torch_module is None else torch_module
    if torch_module is None:
        return []
    try:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is None or not cuda.is_available():
            return []
        count = _non_negative_int(cuda.device_count(), 0)
    except Exception as exc:
        logger.debug("CUDA device detection failed: %s", exc, exc_info=True)
        return []
    return [f"cuda:{index}" for index in range(count)]


class ComputeRouter:
    """算力路由调度器"""
    
    def __init__(self):
        self._lock = threading.Lock()
        self._device_loads: Dict[str, int] = {} # 设备名 -> 运行的任务数
        self._initialize_devices()

    def _initialize_devices(self):
        """初始化可用设备列表"""
        self.available_devices = []
        self._device_loads.clear()
        for name in _detect_cuda_devices():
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
            
            cuda_devices = [
                d for d in self.available_devices
                if isinstance(d, str) and d.startswith("cuda")
            ]
            if not cuda_devices:
                return "cpu"
            
            # 排序：按任务负载升序
            sorted_devices = sorted(
                cuda_devices,
                key=lambda d: _non_negative_int(self._device_loads.get(d), 0),
            )
            best_device = sorted_devices[0]
            
            # 更新负载计数
            self._device_loads[best_device] = (
                _non_negative_int(self._device_loads.get(best_device), 0) + 1
            )
            logger.info(f"[Router] 任务路由成功 -> {best_device} (当前负载: {self._device_loads[best_device]})")
            return best_device

    def release_task(self, device: str):
        """任务结束，释放负载占用"""
        with self._lock:
            if device in self._device_loads:
                self._device_loads[device] = max(
                    0,
                    _non_negative_int(self._device_loads[device], 0) - 1,
                )
                logger.debug(f"[Router] 任务释放 <- {device} (剩余负载: {self._device_loads[device]})")

_compute_router_instance: ComputeRouter | None = None
_compute_router_lock = threading.Lock()


def get_compute_router() -> ComputeRouter:
    """Return the shared router, creating its hardware topology on first use."""

    global _compute_router_instance
    if _compute_router_instance is None:
        with _compute_router_lock:
            if _compute_router_instance is None:
                _compute_router_instance = ComputeRouter()
    return _compute_router_instance


def __getattr__(name: str):
    """Preserve the legacy module-level singleton as a lazy attribute."""

    if name == "compute_router":
        return get_compute_router()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
