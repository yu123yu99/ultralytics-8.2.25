#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式推理管理器 (Distributed Inference Manager)
管理跨节点负载均衡与算力集群拓扑。
"""

import time
from typing import Dict, Any
from yolov8.utils.common.event_bus import event_bus


class DistributedInferenceManager:
    """集群算力分发中枢"""

    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}

    def register_node(self, node_id: str, capacity: float):
        self.nodes[node_id] = {
            "capacity": capacity,
            "load": 0.0,
            "last_seen": time.time(),
        }
        event_bus.publish("NODE_REGISTERED", {"id": node_id}, sender="DistManager")

    def dispatch_task(self, task_id: str) -> str:
        """简单的最少负载优先调度"""
        if not self.nodes:
            return "local"
        target = min(self.nodes.items(), key=lambda x: x[1]["load"])[0]
        self.nodes[target]["load"] += 0.1
        return target

    def get_topology(self) -> Dict[str, Any]:
        return {"nodes": self.nodes, "count": len(self.nodes)}


distributed_manager = DistributedInferenceManager()
