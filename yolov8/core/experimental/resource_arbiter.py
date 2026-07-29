#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件资源仲裁器 (Hardware Resource Arbiter)
负责监控 CPU/GPU/显存负载，并根据优先级动态调整各任务的计算权重。
"""

import time
import threading
import logging
import math
from typing import Dict, Any, Optional
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, min(maximum, number))


def _normalized_load_value(value: Any) -> float:
    return _bounded_float(value, 0.0, 0.0, 1.0)


class ResourceArbiter:
    """动态算力仲裁引擎"""

    def __init__(
        self,
        mem_threshold: Optional[float] = None,
        compute_threshold: Optional[float] = None,
        cfg: Any = None,
    ):
        from yolov8.utils.common.env_config import get_config_manager

        self.cfg = cfg or get_config_manager()
        config_mem = (
            self.cfg.get("optimization.arbiter.mem_threshold", 0.90)
            if self.cfg
            else 0.90
        )
        config_compute = (
            self.cfg.get("optimization.arbiter.compute_threshold", 0.85)
            if self.cfg
            else 0.85
        )

        self.mem_threshold = _bounded_float(
            mem_threshold if mem_threshold is not None else config_mem, 0.90, 0.0, 1.0
        )
        self.compute_threshold = _bounded_float(
            compute_threshold if compute_threshold is not None else config_compute,
            0.85,
            0.0,
            1.0,
        )
        self.tasks: Dict[
            str, Any
        ] = {}  # task_id -> {priority, current_fps, target_fps}
        self._stop_event = threading.Event()
        self._monitor_thread = threading.Thread(
            target=self._resource_monitor_loop, daemon=True
        )
        self._lock = threading.Lock()

    def register_task(self, task_id: str, priority: int = 1, target_fps: float = 30.0):
        """注册受控任务（如视频流）"""
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        try:
            priority_value = float(priority)
            target_fps = float(target_fps)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("priority and target_fps must be numeric") from exc
        if (
            not math.isfinite(priority_value)
            or priority_value < 1.0
            or not math.isfinite(target_fps)
            or target_fps <= 0.0
        ):
            raise ValueError("priority must be >= 1 and target_fps must be positive")
        priority = int(priority_value)

        with self._lock:
            self.tasks[task_id] = {
                "priority": priority,  # 1: Low, 5: Critical
                "target_fps": target_fps,
                "current_fps": target_fps,
                "last_active": time.time(),
            }
            logger.info(
                "[Arbiter] Task %s registered with priority %s", task_id, priority
            )

    def start(self):
        """启动资源监控闭环"""
        if not self._monitor_thread.is_alive():
            self._monitor_thread.start()

    def _get_hardware_load(self) -> Dict[str, float]:
        """获取当前硬件负载快照 (Mock 实现，需接实际监控模块)"""
        try:
            import torch

            vram_usage = 0.0
            if torch.cuda.is_available():
                # 计算显存占用率
                t = torch.cuda.get_device_properties(0).total_memory
                r = torch.cuda.memory_reserved(0)
                vram_usage = r / t

            # 此处可扩展 CPU/NPU 监控
            return {"vram": vram_usage, "compute": 0.5}
        except Exception:
            return {"vram": 0.0, "compute": 0.0}

    @staticmethod
    def _normalize_load_snapshot(load: Any) -> Dict[str, float]:
        if not isinstance(load, dict):
            return {"vram": 0.0, "compute": 0.0}
        return {
            "vram": _normalized_load_value(load.get("vram")),
            "compute": _normalized_load_value(load.get("compute")),
        }

    def _resource_monitor_loop(self):
        """核心仲裁循环"""
        while not self._stop_event.is_set():
            load = self._normalize_load_snapshot(self._get_hardware_load())

            offload_multiplier = 1.05
            monitor_interval = 1.0
            if self.cfg:
                offload_multiplier = float(
                    self.cfg.get("optimization.arbiter.offload_multiplier", 1.05)
                )
                monitor_interval = float(
                    self.cfg.get("optimization.arbiter.monitor_interval_sec", 1.0)
                )

            # ✅ 巅峰级优化：如果负载极高，先尝试集群卸载
            if load["vram"] > self.mem_threshold * offload_multiplier and self.tasks:
                self._try_cluster_offload()

            # 如果显存或算力超过阈值，启动压制 (Throttle)
            if (
                load["vram"] > self.mem_threshold
                or load["compute"] > self.compute_threshold
            ):
                self._apply_throttling()
            else:
                self._apply_recovery()

            time.sleep(monitor_interval)  # 每秒仲裁一次

    def _apply_throttling(self):
        """执行负载压制：优先级低的任务首当其冲"""
        with self._lock:
            # 排序：按优先级升序，优先级越低越先被压制
            sorted_tasks = sorted(self.tasks.items(), key=lambda x: x[1]["priority"])

            min_fps = 5.0
            throttle_factor = 0.5
            if self.cfg:
                min_fps = float(self.cfg.get("optimization.arbiter.min_fps", 5.0))
                throttle_factor = float(
                    self.cfg.get("optimization.arbiter.throttle_factor", 0.5)
                )

            for tid, info in sorted_tasks:
                if info["current_fps"] > min_fps:  # 最低保留 min_fps
                    old_fps = info["current_fps"]
                    info["current_fps"] = max(
                        min_fps, info["current_fps"] * throttle_factor
                    )
                    self._emit_adjustment(tid, info["current_fps"])
                    logger.warning(
                        "[Arbiter] Throttling task %s: %s -> %s FPS",
                        tid,
                        old_fps,
                        info["current_fps"],
                    )
                    break  # 每次压制一个，逐步降压

    def _apply_recovery(self):
        """执行负载恢复：优先级高的任务优先恢复"""
        with self._lock:
            sorted_tasks = sorted(
                self.tasks.items(), key=lambda x: x[1]["priority"], reverse=True
            )

            recovery_step = 5.0
            if self.cfg:
                recovery_step = float(
                    self.cfg.get("optimization.arbiter.recovery_step_fps", 5.0)
                )

            for tid, info in sorted_tasks:
                if info["current_fps"] < info["target_fps"]:
                    info["current_fps"] = min(
                        info["target_fps"], info["current_fps"] + recovery_step
                    )
                    self._emit_adjustment(tid, info["current_fps"])
                    break

    def _try_cluster_offload(self):
        """尝试将任务卸载到集群其他节点"""
        try:
            from yolov8.core.cluster_manager import cluster_manager

            if not cluster_manager.running:
                return

            with self._lock:
                if not self.tasks:
                    return
                # 挑选最低优先级的任务进行卸载
                tid = min(self.tasks.keys(), key=lambda x: self.tasks[x]["priority"])
                # 假设此处能获取流地址
                cluster_manager.request_offload(tid, f"stream_from_{tid}")
        except Exception as _e:
            logger.debug("Resource offload request failed: %s", _e, exc_info=True)

    def _emit_adjustment(self, task_id: str, new_fps: float):
        """通过事件总线发布频率调整指令"""
        try:
            event_bus.publish(
                "RESOURCE_FPS_ADJUST",
                {
                    "task_id": task_id,
                    "fps": new_fps,
                    "reason": "Hardware Load Arbitration",
                },
                sender="ResourceArbiter",
            )
        except Exception as exc:
            logger.debug(
                "Resource adjustment event publish failed: %s",
                exc,
                exc_info=True,
            )


# 单例
resource_arbiter = ResourceArbiter()
