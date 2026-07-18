from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional

import torch


class DistributedTrainingMonitoringMixin:
    def start_performance_monitoring(self, interval: float = 5.0):
        """
        启动性能监控

        Args:
            interval: 监控间隔（秒）
        """
        if isinstance(interval, bool) or not isinstance(interval, (int, float)):
            raise TypeError("interval must be a real number")
        interval = float(interval)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and greater than zero")

        if self.performance_monitor_enabled:
            self.logger.warning("性能监控已在运行")
            return

        self.performance_monitor_enabled = True
        self.monitoring_interval = interval

        def monitor_loop():
            while self.performance_monitor_enabled:
                try:
                    metrics = self._collect_performance_metrics()
                    if metrics:
                        self.performance_metrics.append(metrics)
                        # 只保留最近1000条记录
                        if len(self.performance_metrics) > 1000:
                            self.performance_metrics = self.performance_metrics[-1000:]
                except Exception as e:
                    self.logger.error(f"性能监控收集失败: {e}")

                for _ in range(max(1, int(self.monitoring_interval * 10))):
                    if not self.performance_monitor_enabled:
                        return
                    time.sleep(self.monitoring_interval / max(1, int(self.monitoring_interval * 10)))

        self.monitoring_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitoring_thread.start()
        self.logger.info(f"性能监控已启动 (间隔: {interval}秒)")

    def stop_performance_monitoring(self):
        """停止性能监控"""
        self.performance_monitor_enabled = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5.0)
        self.logger.info("性能监控已停止")

    def _collect_performance_metrics(self) -> Optional[Dict[str, Any]]:
        """收集性能指标"""
        if not self.is_distributed:
            return None

        metrics = {
            "timestamp": time.time(),
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
        }

        # GPU利用率
        if torch.cuda.is_available() and self.local_rank >= 0:
            try:
                metrics["gpu_utilization"] = self.get_gpu_utilization(self.local_rank)

                # GPU内存使用
                if torch.cuda.is_available():
                    metrics["gpu_memory_used"] = torch.cuda.memory_allocated(self.local_rank) / 1024**3  # GB
                    metrics["gpu_memory_reserved"] = torch.cuda.memory_reserved(self.local_rank) / 1024**3  # GB
            except Exception as e:
                self.logger.debug(f"收集GPU指标失败: {e}")

        return metrics

    def get_performance_report(self) -> Dict[str, Any]:
        """
        获取性能报告

        Returns:
            性能报告字典
        """
        if not self.performance_metrics:
            return {"message": "暂无性能数据"}

        # 计算统计信息
        gpu_utils = [m.get("gpu_utilization", 0) for m in self.performance_metrics if "gpu_utilization" in m]
        gpu_memories = [m.get("gpu_memory_used", 0) for m in self.performance_metrics if "gpu_memory_used" in m]

        report = {
            "total_samples": len(self.performance_metrics),
            "monitoring_duration": (
                (self.performance_metrics[-1]["timestamp"] - self.performance_metrics[0]["timestamp"])
                if len(self.performance_metrics) > 1
                else 0
            ),
            "gpu_utilization": (
                {
                    "mean": sum(gpu_utils) / len(gpu_utils) if gpu_utils else 0,
                    "min": min(gpu_utils) if gpu_utils else 0,
                    "max": max(gpu_utils) if gpu_utils else 0,
                }
                if gpu_utils
                else None
            ),
            "gpu_memory": (
                {
                    "mean": sum(gpu_memories) / len(gpu_memories) if gpu_memories else 0,
                    "min": min(gpu_memories) if gpu_memories else 0,
                    "max": max(gpu_memories) if gpu_memories else 0,
                }
                if gpu_memories
                else None
            ),
        }

        return report



__all__ = ["DistributedTrainingMonitoringMixin"]
