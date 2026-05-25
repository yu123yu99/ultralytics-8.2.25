#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distributed training manager facade."""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Dict, List, Optional

from yolov8.utils.distributed_training_core import DistributedTrainingCoreMixin
from yolov8.utils.distributed_training_gpu_load import DistributedTrainingGpuLoadMixin
from yolov8.utils.distributed_training_monitoring import DistributedTrainingMonitoringMixin
from yolov8.utils.distributed_training_multi_node import DistributedTrainingMultiNodeMixin
from yolov8.utils.distributed_training_recovery import DistributedTrainingRecoveryMixin


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


class DistributedTrainingManager(
    DistributedTrainingCoreMixin,
    DistributedTrainingMultiNodeMixin,
    DistributedTrainingGpuLoadMixin,
    DistributedTrainingRecoveryMixin,
    DistributedTrainingMonitoringMixin,
):
    """Manage single-node and multi-node distributed training helpers."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.is_distributed = False
        self.rank = -1
        self.world_size = 1
        self.local_rank = -1
        self.master_addr = os.environ.get("MASTER_ADDR", "localhost")
        self.master_port = _env_int("MASTER_PORT", 29500)

        self._total_trainings = 0
        self._distributed_trainings = 0
        self._single_gpu_trainings = 0

        self.node_list: List[str] = []
        self.nodes_per_node: int = _env_int("YOLO_DISTRIBUTED_GPUS_PER_NODE", 1)
        self.node_rank: int = _env_int("NODE_RANK", 0)

        self.gpu_loads: Dict[int, float] = {}
        self.gpu_utilization_history: Dict[int, List[float]] = {}
        self.load_balancing_enabled = _env_bool("YOLO_DISTRIBUTED_LOAD_BALANCING", True)
        self.load_balance_strategy = os.environ.get("YOLO_DISTRIBUTED_LOAD_BALANCE_STRATEGY", "round_robin")
        self.gpu_performance_scores: Dict[int, float] = {}
        self.batch_size_per_gpu: Dict[int, int] = {}
        self.gpu_task_counts: Dict[int, int] = {}
        self.dynamic_batch_adjustment: bool = _env_bool("YOLO_DISTRIBUTED_DYNAMIC_BATCH", True)
        self.load_balance_window: int = _env_int("YOLO_DISTRIBUTED_LOAD_BALANCE_WINDOW", 10)

        self.checkpoint_dir: Optional[str] = os.environ.get("YOLO_DISTRIBUTED_CHECKPOINT_DIR")
        self.auto_resume: bool = _env_bool("YOLO_DISTRIBUTED_AUTO_RESUME", True)
        self.max_failures: int = _env_int("YOLO_DISTRIBUTED_MAX_FAILURES", 3)
        self.failure_count: int = 0
        self.last_checkpoint: Optional[str] = None
        self.failure_history: List[Dict[str, Any]] = []
        self.auto_retry: bool = _env_bool("YOLO_DISTRIBUTED_AUTO_RETRY", True)
        self.retry_delay: float = _env_float("YOLO_DISTRIBUTED_RETRY_DELAY", 5.0)
        self.health_check_interval: float = _env_float("YOLO_DISTRIBUTED_HEALTH_CHECK_INTERVAL", 10.0)
        self.gpu_health_status: Dict[int, bool] = {}

        self.performance_monitor_enabled: bool = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self.monitoring_interval: float = _env_float("YOLO_DISTRIBUTED_MONITORING_INTERVAL", 5.0)
        self.performance_metrics: List[Dict[str, Any]] = []

        self.on_failure_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self.on_recovery_callbacks: List[Callable[[Dict[str, Any]], None]] = []


def create_distributed_training_manager(logger: Optional[logging.Logger] = None) -> DistributedTrainingManager:
    return DistributedTrainingManager(logger)


_distributed_manager: Optional[DistributedTrainingManager] = None


def get_distributed_manager(logger: Optional[logging.Logger] = None) -> DistributedTrainingManager:
    global _distributed_manager
    if _distributed_manager is None:
        _distributed_manager = DistributedTrainingManager(logger)
    return _distributed_manager


__all__ = [
    "DistributedTrainingManager",
    "create_distributed_training_manager",
    "get_distributed_manager",
]
