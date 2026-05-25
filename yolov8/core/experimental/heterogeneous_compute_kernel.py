#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异构算力自适应内核 (Heterogeneous Compute Kernel)
实现 CPU/GPU/NPU 的算子级动态分摊与热迁移。
"""

import threading
from typing import Dict, Any
from yolov8.utils.common.event_bus import event_bus

class HeterogeneousComputeKernel:
    """多后端算力调度内核"""
    
    def __init__(self):
        self.backends = {
            "CPU": {"load": 0.0, "power": 15},
            "GPU": {"load": 0.0, "power": 120},
            "NPU": {"load": 0.0, "power": 5}
        }
        self.assignments: Dict[str, str] = {
            "YOLO_DET": "GPU",
            "VLM_INF": "GPU",
            "KG_REASON": "CPU"
        }
        self.lock = threading.Lock()

    def rebalance(self, power_limit: float):
        """执行能效对齐重平衡"""
        with self.lock:
            if power_limit < 50 and self.assignments["VLM_INF"] == "GPU":
                 old = self.assignments["VLM_INF"]
                 self.assignments["VLM_INF"] = "NPU"
                 event_bus.publish("COMPUTE_MIGRATION", {"task": "VLM_INF", "from": old, "to": "NPU"}, sender="ComputeKernel")

    def get_status(self) -> Dict[str, Any]:
        return {"assignments": self.assignments, "backends": self.backends}

compute_kernel = HeterogeneousComputeKernel()
