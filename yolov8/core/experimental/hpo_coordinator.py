#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HPO 任务协调器 (HPO Coordinator)
负责分布式超参数搜索的任务分发与结果对齐回调。
"""

import threading
from typing import Dict, List, Any, Optional, Callable
from yolov8.utils.common.event_bus import event_bus

class HPOCoordinator:
    """分布式 HPO 任务分发中枢"""
    
    def __init__(self):
        self.running_tasks: Dict[str, Any] = {}
        self.lock = threading.Lock()
        self.is_searching = False

    def distribute_search(self, nodes: List[str], param_batches: List[Dict[str, float]]):
        """🔴 核心：分发搜索批次至多节点"""
        self.is_searching = True
        event_bus.publish("HPO_STATUS", {"action": "search_start", "node_count": len(nodes)}, sender="HPOCoordinator")
        
        # 实际逻辑中通过 RPC 或分布式消息队列分发
        # 这里模拟异步回调链路
        pass

    def on_node_result(self, node_id: str, score: float, params: Dict[str, float]):
        """处理来自节点的评估结果回调"""
        with self.lock:
            self.running_tasks[node_id] = {"score": score, "params": params}
            
            # 发布进度同步至 UI
            event_bus.publish("HPO_METRICS_SYNC", {
                "node_id": node_id,
                "current_best": score,
                "params": params
            }, sender="HPOCoordinator")

    def stop_search(self):
        """强制终止全球搜索任务"""
        self.is_searching = False
        event_bus.publish("HPO_STATUS", {"action": "search_stopped"}, sender="HPOCoordinator")

# 全局单例
hpo_coordinator = HPOCoordinator()
