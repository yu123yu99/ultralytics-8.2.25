#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
System Health Service
整合原 system_monitor.py, system_diagnostics.py 和 health_monitor.py。
提供统一的硬件状态采样、系统环境诊断及内存泄露预警。
"""

import os
import sys
import platform
import threading
import logging
import psutil
from datetime import datetime
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

# 硬件加速依赖 (可选)
try:
    import pynvml

    HAS_NVML = True
except ImportError:
    HAS_NVML = False


class SystemHealthService:
    """统筹系统健康、资源监控与诊断的类"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SystemHealthService, cls).__new__(cls)
            return cls._instance

    def __init__(self, cfg=None):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self.cfg = cfg
        self.process = psutil.Process(os.getpid())
        self.nvml_active = False
        self._init_nvml()
        self.last_memory_mb = 0
        self._memory_leak_threshold = (
            float(self.cfg.get("system.health.memory_leak_threshold", 50.0))
            if self.cfg
            else 50.0
        )
        self.warnings = []

    def register_warning(self, msg: str):
        if msg not in self.warnings:
            self.warnings.append(msg)
            logger.warning(f"[SystemHealth] 注册系统级警告: {msg}")

    def clear_warnings(self):
        self.warnings.clear()

    def _init_nvml(self):
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self.nvml_active = True
            except Exception as e:
                self.nvml_active = False
                logger.debug(
                    "[SystemHealth] NVML initialization failed: %s", e, exc_info=True
                )

    def collect_full_diagnostics(self) -> Dict[str, Any]:
        """执行全量系统快照诊断"""
        diag = {
            "timestamp": datetime.now().isoformat(),
            "env": {
                "python": sys.version.split()[0],
                "os": f"{platform.system()} {platform.release()}",
                "cpu_count": psutil.cpu_count(),
                "cwd": os.getcwd(),
            },
            "resources": self.get_resource_stats(),
            "warnings": list(self.warnings),
        }
        return diag

    def get_resource_stats(self) -> Dict[str, Any]:
        """获取实时硬件负载统计"""
        stats = {
            "cpu": psutil.cpu_percent(),
            "ram": psutil.virtual_memory().percent,
            "proc_mem_mb": round(self.process.memory_info().rss / (1024 * 1024), 2),
            "gpu": {"active": False},
        }

        if self.nvml_active:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                stats["gpu"] = {
                    "active": True,
                    "load": util.gpu,
                    "vram": round((mem.used / mem.total) * 100, 1),
                    "temp": pynvml.nvmlDeviceGetTemperature(
                        handle, pynvml.NVML_TEMPERATURE_GPU
                    ),
                }
            except Exception as e:
                stats["gpu"]["active"] = False
                logger.debug(
                    "[SystemHealth] GPU stats collection failed: %s", e, exc_info=True
                )

        return stats

    def check_memory_leak(self, threshold_mb: float = None) -> Tuple[bool, float]:
        """检查自上次检查以来的内存增长量 (内存斜率检查)"""
        limit = (
            threshold_mb if threshold_mb is not None else self._memory_leak_threshold
        )
        current_mb = self.process.memory_info().rss / (1024 * 1024)
        diff = current_mb - self.last_memory_mb if self.last_memory_mb > 0 else 0
        self.last_memory_mb = current_mb
        return (diff > limit), diff

    def shutdown(self):
        if self.nvml_active:
            try:
                pynvml.nvmlShutdown()
            except Exception as _e:
                logger.debug(
                    "[SystemHealth] NVML shutdown failed: %s", _e, exc_info=True
                )


# 指向 PySide6 线程的适配器
def get_monitor_thread_class():
    """按需返回适用于 GUI 的 QThread 子类，避免在非 GUI 环境导入 PySide6"""
    from PySide6.QtCore import QThread, Signal
    import logging

    class SystemMonitorThread(QThread):
        stats_updated = Signal(dict)

        def __init__(self, interval=1.0):
            super().__init__()
            self.interval = interval
            self.running = True
            self.service = SystemHealthService()
            self._logger = logging.getLogger("SystemMonitorThread")

        def run(self):
            while self.running:
                try:
                    stats = self.service.get_resource_stats()
                    self.stats_updated.emit(stats)
                except Exception as e:
                    self._logger.warning(f"无法读取系统硬件统计: {e}")

                # 不使用会导致休眠卡死的原生 time.sleep()
                # 换用 QThread.msleep 让事件循环保持健康响应
                self.msleep(int(self.interval * 1000))

        def stop(self):
            self.running = False
            # 🔴 [防死锁修复]: 添加 Wait Timeout 避免底层 NVML 长锁直接瘫痪主程序退出
            if not self.wait(timeout=3000):
                self._logger.error("监控线程拒绝在 3 秒内心跳退出，已执行强杀隔离。")
                self.terminate()

    return SystemMonitorThread


# 全局入口
health_svc = SystemHealthService()
