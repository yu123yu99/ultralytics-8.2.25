#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行时性能监控仪表盘
提供实时 CPU/GPU/内存使用率监控和性能统计
"""
import time
import threading
import psutil
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import logging

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from yolov8.utils.common.event_bus import event_bus
    EVENT_BUS_AVAILABLE = True
except ImportError:
    EVENT_BUS_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class PerformanceSnapshot:
    """性能快照数据类"""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    gpu_percent: Optional[float] = None
    gpu_memory_percent: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    gpu_temperature: Optional[float] = None
    gpu_power_watts: Optional[float] = None
    gpu_clock_mhz: Optional[int] = None
    disk_read_mb_s: Optional[float] = None
    disk_write_mb_s: Optional[float] = None
    inference_fps: Optional[float] = None
    inference_latency_ms: Optional[float] = None


@dataclass
class AlertThreshold:
    """告警阈值配置"""
    cpu_warning: float = 80.0
    cpu_critical: float = 95.0
    memory_warning: float = 80.0
    memory_critical: float = 95.0
    gpu_warning: float = 85.0
    gpu_critical: float = 95.0
    latency_warning_ms: float = 100.0
    latency_critical_ms: float = 200.0


class RuntimeDashboard:
    """运行时性能监控仪表盘"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        """单例模式"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(
        self,
        update_interval: float = 1.0,
        history_size: int = 60,
        thresholds: Optional[AlertThreshold] = None,
    ):
        """
        初始化运行时仪表盘

        Args:
            update_interval: 更新间隔（秒）
            history_size: 历史记录大小
            thresholds: 告警阈值
        """
        if self._initialized:
            return

        self.update_interval = update_interval
        self.history_size = history_size
        self.thresholds = thresholds or AlertThreshold()

        # 历史数据
        self.snapshots: deque = deque(maxlen=history_size)
        
        # 推理统计
        self._inference_times: deque = deque(maxlen=100)
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._current_fps = 0.0

        # 运行状态
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        # 回调
        self._update_callbacks: List[Callable[[PerformanceSnapshot], None]] = []
        self._alert_callbacks: List[Callable[[str, str, float], None]] = []

        self._initialized = True
        logger.info("RuntimeDashboard 初始化完成")

    def start(self):
        """启动实时监控"""
        if self._running:
            return

        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("RuntimeDashboard 已启动")

    def stop(self):
        """停止实时监控"""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.info("RuntimeDashboard 已停止")

    def _monitor_loop(self):
        """监控循环"""
        while self._running:
            try:
                snapshot = self._collect_snapshot()
                self.snapshots.append(snapshot)

                # 检查告警
                self._check_alerts(snapshot)

                # 触发回调
                for callback in self._update_callbacks:
                    try:
                        callback(snapshot)
                    except Exception as e:
                        logger.warning(f"回调执行失败: {e}")

                # 发布到事件总线
                if EVENT_BUS_AVAILABLE:
                    event_bus.publish("PERFORMANCE_UPDATE", {
                        "cpu": snapshot.cpu_percent,
                        "memory": snapshot.memory_percent,
                        "gpu": snapshot.gpu_percent,
                        "fps": snapshot.inference_fps,
                        "latency": snapshot.inference_latency_ms,
                    }, sender="RuntimeDashboard")

            except Exception as e:
                logger.error(f"监控循环错误: {e}")

            # 响应式休眠，避免阻塞 stop()
            for _ in range(max(1, int(self.update_interval * 10))):
                if not self._running:
                    return
                time.sleep(self.update_interval / max(1, int(self.update_interval * 10)))

    def _collect_snapshot(self) -> PerformanceSnapshot:
        """收集性能快照"""
        # CPU 和内存
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()

        snapshot = PerformanceSnapshot(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_used_mb=memory.used / 1024 / 1024,
        )

        # 磁盘 I/O
        try:
            disk_io = psutil.disk_io_counters()
            if hasattr(self, '_last_disk_io'):
                time_delta = time.time() - self._last_disk_time
                if time_delta > 0:
                    read_bytes = disk_io.read_bytes - self._last_disk_io.read_bytes
                    write_bytes = disk_io.write_bytes - self._last_disk_io.write_bytes
                    snapshot.disk_read_mb_s = (read_bytes / time_delta) / 1024 / 1024
                    snapshot.disk_write_mb_s = (write_bytes / time_delta) / 1024 / 1024
            self._last_disk_io = disk_io
            self._last_disk_time = time.time()
        except Exception as e:
            logger.debug(f"磁盘 I/O 信息获取失败: {e}")

        # GPU（如果可用）
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                gpu_id = torch.cuda.current_device()
                snapshot.gpu_memory_used_mb = torch.cuda.memory_allocated(gpu_id) / 1024 / 1024
                snapshot.gpu_memory_percent = (
                    torch.cuda.memory_allocated(gpu_id) / 
                    torch.cuda.get_device_properties(gpu_id).total_memory * 100
                )
                # GPU 详细信息需要 pynvml
                try:
                    import pynvml
                    if not hasattr(self, '_nvml_initialized'):
                        pynvml.nvmlInit()
                        self._nvml_initialized = True
                    
                    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                    
                    # GPU 利用率
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    snapshot.gpu_percent = util.gpu
                    
                    # GPU 温度 (摄氏度)
                    snapshot.gpu_temperature = pynvml.nvmlDeviceGetTemperature(
                        handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                    
                    # GPU 功率 (瓦特)
                    power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                    snapshot.gpu_power_watts = power_mw / 1000.0
                    
                    # GPU 时钟频率 (MHz)
                    snapshot.gpu_clock_mhz = pynvml.nvmlDeviceGetClockInfo(
                        handle, pynvml.NVML_CLOCK_GRAPHICS
                    )
                except ImportError:
                    logger.debug("pynvml 未安装，跳过详细 GPU 监控")
                except Exception as e:
                    logger.debug(f"pynvml GPU 信息获取失败: {e}")
            except Exception as e:
                logger.debug(f"GPU 信息获取失败: {e}")

        # 推理统计
        snapshot.inference_fps = self._current_fps
        if self._inference_times:
            snapshot.inference_latency_ms = (
                sum(self._inference_times) / len(self._inference_times) * 1000
            )

        return snapshot

    def _check_alerts(self, snapshot: PerformanceSnapshot):
        """检查并触发告警"""
        alerts = []

        # CPU 告警
        if snapshot.cpu_percent >= self.thresholds.cpu_critical:
            alerts.append(("cpu", "critical", snapshot.cpu_percent))
        elif snapshot.cpu_percent >= self.thresholds.cpu_warning:
            alerts.append(("cpu", "warning", snapshot.cpu_percent))

        # 内存告警
        if snapshot.memory_percent >= self.thresholds.memory_critical:
            alerts.append(("memory", "critical", snapshot.memory_percent))
        elif snapshot.memory_percent >= self.thresholds.memory_warning:
            alerts.append(("memory", "warning", snapshot.memory_percent))

        # GPU 告警
        if snapshot.gpu_percent is not None:
            if snapshot.gpu_percent >= self.thresholds.gpu_critical:
                alerts.append(("gpu", "critical", snapshot.gpu_percent))
            elif snapshot.gpu_percent >= self.thresholds.gpu_warning:
                alerts.append(("gpu", "warning", snapshot.gpu_percent))

        # 延迟告警
        if snapshot.inference_latency_ms is not None:
            if snapshot.inference_latency_ms >= self.thresholds.latency_critical_ms:
                alerts.append(("latency", "critical", snapshot.inference_latency_ms))
            elif snapshot.inference_latency_ms >= self.thresholds.latency_warning_ms:
                alerts.append(("latency", "warning", snapshot.inference_latency_ms))

        # 触发告警回调
        for metric, level, value in alerts:
            for callback in self._alert_callbacks:
                try:
                    callback(metric, level, value)
                except Exception as e:
                    logger.warning(f"告警回调执行失败: {e}")

            # 发布到事件总线
            if EVENT_BUS_AVAILABLE:
                event_bus.publish("PERFORMANCE_ALERT", {
                    "metric": metric,
                    "level": level,
                    "value": value,
                }, sender="RuntimeDashboard")

    def record_inference(self, latency_seconds: float):
        """
        记录一次推理

        Args:
            latency_seconds: 推理延迟（秒）
        """
        self._inference_times.append(latency_seconds)
        self._frame_count += 1

        # 计算 FPS
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._last_fps_time = now

    def add_update_callback(self, callback: Callable[[PerformanceSnapshot], None]):
        """添加更新回调"""
        self._update_callbacks.append(callback)

    def add_alert_callback(self, callback: Callable[[str, str, float], None]):
        """添加告警回调"""
        self._alert_callbacks.append(callback)

    def get_current_snapshot(self) -> Optional[PerformanceSnapshot]:
        """获取最新快照"""
        return self.snapshots[-1] if self.snapshots else None

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.snapshots:
            return {}

        snapshots = list(self.snapshots)
        return {
            "timestamp": datetime.now().isoformat(),
            "samples": len(snapshots),
            "cpu": {
                "current": snapshots[-1].cpu_percent,
                "avg": sum(s.cpu_percent for s in snapshots) / len(snapshots),
                "max": max(s.cpu_percent for s in snapshots),
            },
            "memory": {
                "current": snapshots[-1].memory_percent,
                "avg": sum(s.memory_percent for s in snapshots) / len(snapshots),
                "max": max(s.memory_percent for s in snapshots),
            },
            "gpu": {
                "current": snapshots[-1].gpu_percent,
                "available": snapshots[-1].gpu_percent is not None,
            },
            "inference": {
                "fps": self._current_fps,
                "latency_ms": (
                    sum(self._inference_times) / len(self._inference_times) * 1000
                    if self._inference_times else None
                ),
            },
        }

    def export_data(self) -> List[Dict[str, Any]]:
        """导出历史数据"""
        return [
            {
                "timestamp": s.timestamp,
                "cpu_percent": s.cpu_percent,
                "memory_percent": s.memory_percent,
                "memory_used_mb": s.memory_used_mb,
                "gpu_percent": s.gpu_percent,
                "gpu_memory_percent": s.gpu_memory_percent,
                "gpu_memory_used_mb": s.gpu_memory_used_mb,
                "inference_fps": s.inference_fps,
                "inference_latency_ms": s.inference_latency_ms,
            }
            for s in self.snapshots
        ]


def get_dashboard() -> RuntimeDashboard:
    """获取运行时仪表盘单例"""
    return RuntimeDashboard()


if __name__ == "__main__":
    # 测试代码
    dashboard = get_dashboard()
    dashboard.start()

    def on_update(snapshot):
        print(f"CPU: {snapshot.cpu_percent:.1f}%, Memory: {snapshot.memory_percent:.1f}%")

    def on_alert(metric, level, value):
        print(f"⚠️ Alert: {metric} {level} - {value:.1f}")

    dashboard.add_update_callback(on_update)
    dashboard.add_alert_callback(on_alert)

    try:
        # 模拟推理
        for i in range(30):
            dashboard.record_inference(0.033)  # 30 FPS
            time.sleep(0.033)
    finally:
        dashboard.stop()
        print("\n统计信息:")
        print(dashboard.get_statistics())
