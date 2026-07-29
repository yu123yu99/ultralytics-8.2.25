#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全局一致性守护盾 (Consistency Guard)
确保大规模分布式节点间的逻辑指纹与版本一致性。
"""

import hashlib
import hmac
import os
import time
from typing import Dict, List, Any

from yolov8.utils.common.event_bus import event_bus


_REJECTED_SECRET_PLACEHOLDERS = frozenset(
    {
        "changeme",
        "change_me",
        "cluster_secret",
        "replace_me",
        "secret",
        "yoloshow_2026",
    }
)


def _resolve_cluster_secret(explicit_secret: str | None) -> str:
    if explicit_secret is not None:
        secret = str(explicit_secret).strip()
    else:
        from yolov8.utils.config import ConfigManager

        config = ConfigManager()
        env_name = str(
            config.get(
                "cluster.consistency_secret_env",
                default="YOLOV8_CLUSTER_SECRET",
            )
            or ""
        ).strip()
        if not env_name:
            raise ValueError("cluster.consistency_secret_env 不能为空")
        secret = os.getenv(env_name, "").strip()
    if secret.lower() in _REJECTED_SECRET_PLACEHOLDERS:
        raise ValueError("集群一致性密钥不能使用示例占位符")
    return secret


class ConsistencyGuard:
    """集群确定性治理中枢"""

    def __init__(self, cluster_secret: str | None = None):
        self.secret = _resolve_cluster_secret(cluster_secret)
        self.local_fingerprint = ""
        self.drift_detected = False
        self.node_versions: Dict[str, str] = {}

    def calculate_logic_fingerprint(self, model_version: str, knowledge_rules: List[str]):
        """生成节点的逻辑确定性指纹"""
        if not self.secret:
            raise RuntimeError(
                "未配置集群一致性密钥，请设置 cluster.consistency_secret_env 指向的环境变量"
            )
        raw_data = f"{model_version}_{''.join(sorted(knowledge_rules))}"
        self.local_fingerprint = hmac.new(
            self.secret.encode("utf-8"),
            raw_data.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return self.local_fingerprint

    def verify_cluster_integrity(self, remote_node_id: str, remote_fingerprint: str):
        """校验远程节点是否存在认知漂移"""
        if not hmac.compare_digest(remote_fingerprint, self.local_fingerprint):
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
            "synced_nodes": len(self.node_versions),
            "configured": bool(self.secret),
        }

# 全局单例
consistency_guard = ConsistencyGuard()
