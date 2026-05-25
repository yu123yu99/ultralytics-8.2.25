#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全局一致性守护盾 (Consistency Guard)
确保大规模分布式节点间的逻辑指纹与版本一致性。
"""

import hashlib
import time
from typing import Dict, List, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class ConsistencyGuard:
    """集群确定性治理中枢"""
    
    def __init__(self, cluster_secret: str = "yoloshow_2026"):
        self.secret = cluster_secret
        self.local_fingerprint = ""
        self.drift_detected = False
        self.node_versions: Dict[str, str] = {}

    def calculate_logic_fingerprint(self, model_version: str, knowledge_rules: List[str]):
        """生成节点的逻辑确定性指纹"""
        raw_data = f"{model_version}_{''.join(sorted(knowledge_rules))}_{self.secret}"
        self.local_fingerprint = hashlib.sha256(raw_data.encode()).hexdigest()
        return self.local_fingerprint

    def verify_cluster_integrity(self, remote_node_id: str, remote_fingerprint: str):
        """校验远程节点是否存在认知漂移"""
        if remote_fingerprint != self.local_fingerprint:
            self.drift_detected = True
            self._trigger_alarm(remote_node_id, remote_fingerprint)
            return False
        
        self.node_versions[remote_node_id] = remote_fingerprint[:8]
        return True

    def _trigger_alarm(self, node_id: str, fingerprint: str):
        """发布一致性冲突告警"""
        event_payload = {
            "level": "critical",
            "type": "CONSISTENCY_DRIFT",
            "node": node_id,
            "actual": fingerprint[:8],
            "expected": self.local_fingerprint[:8],
            "timestamp": time.time()
        }
        event_bus.publish("SYSTEM_GOVERNANCE_ALARM", event_payload, sender="ConsistencyGuard")

    def get_governance_report(self) -> Dict[str, Any]:
        """获取集群治理报告"""
        return {
            "status": "HEALTHY" if not self.drift_detected else "CONFLICT",
            "local_hash": self.local_fingerprint,
            "synced_nodes": len(self.node_versions)
        }

# 全局单例
consistency_guard = ConsistencyGuard()
