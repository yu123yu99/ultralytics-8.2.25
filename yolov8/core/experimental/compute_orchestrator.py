#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态算力编排器 (Dynamic Compute Orchestrator)
实现集群负载监测与推理任务的实时调度重分布。
"""

import time
import threading
import math
from typing import Dict, List, Any, Optional
from yolov8.utils.performance_monitor import PerformanceMonitor
from yolov8.utils.common.event_bus import event_bus

class ComputeOrchestrator:
    """集群算力负载均衡与任务调度中枢"""
    
    def __init__(self):
        self.perf_monitor = PerformanceMonitor()
        self.node_loads: Dict[str, Dict[str, Any]] = {} # node_id -> load_stats
        self.running = False
        self._monitor_thread: Optional[threading.Thread] = None

    @staticmethod
    def _coerce_load_score(value: Any) -> Optional[float]:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score):
            return None
        return max(0.0, min(1.0, score))

    def start(self):
        """启动算力监测逻辑"""
        self.running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def _monitor_loop(self):
        """实时负载采样循环"""
        while self.running:
            # 获取本地负载
            local_stats = self.perf_monitor.get_current_stats()
            # 简化版：计算综合压力值 (0.0 - 1.0)
            load_score = (local_stats.get('cpu_usage', 0) + local_stats.get('gpu_usage', 0)) / 200.0
            
            # 发布本地负载至联邦链路
            event_bus.publish("NODE_LOAD_SYNC", {
                "node_id": "local_node",
                "load_score": load_score,
                "latency_ms": local_stats.get('inference_time', 0)
            }, sender="ComputeOrchestrator")
            
            # 检查是否需要触发任务迁移 (负载阈值 > 0.85)
            if load_score > 0.85:
                self._request_task_offload()
                
            time.sleep(1.0)

    def _request_task_offload(self):
        """请求将非核心任务迁移至低负载节点"""
        # 寻找负载最低的远程节点
        best_node = None
        min_load = 1.0
        for nid, stats in self.node_loads.items():
            if not isinstance(stats, dict):
                continue
            load_score = self._coerce_load_score(stats.get('load_score'))
            if load_score is None:
                continue
            if load_score < min_load:
                min_load = load_score
                best_node = nid
        
        if best_node and min_load < 0.6:
            event_bus.publish("TASK_MIGRATION_REQ", {
                "target_node": best_node,
                "task_type": "vlm_inference",
                "reason": "local_overload"
            }, sender="ComputeOrchestrator")
            return True
        return False

    def handle_remote_load(self, payload: Dict[str, Any]):
        """处理来自远程节点的负载同步信号"""
        if not isinstance(payload, dict):
            return False
        nid = str(payload.get("node_id", "") or "").strip()
        if not nid:
            return False
        load_score = self._coerce_load_score(payload.get("load_score"))
        if load_score is None:
            return False
        normalized = dict(payload)
        normalized["node_id"] = nid
        normalized["load_score"] = load_score
        self.node_loads[nid] = normalized
        return True

_compute_orchestrator: ComputeOrchestrator | None = None


def get_compute_orchestrator() -> ComputeOrchestrator:
    global _compute_orchestrator
    if _compute_orchestrator is None:
        _compute_orchestrator = ComputeOrchestrator()
    return _compute_orchestrator


class _LazyComputeOrchestrator:
    def __getattr__(self, name: str):
        return getattr(get_compute_orchestrator(), name)


compute_orchestrator = _LazyComputeOrchestrator()
