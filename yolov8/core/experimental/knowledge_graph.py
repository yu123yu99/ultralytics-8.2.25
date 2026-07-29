#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自主演化知识图谱 (Knowledge Graph)
存储场景三元组并执行逻辑审计。
"""

import time
from typing import List, Dict, Any, Set
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


class KnowledgeGraph:
    """场景级时空知识图谱"""

    def __init__(self, history_size: int = 1000):
        self.nodes: Set[str] = set()
        self.edges: List[
            Dict[str, Any]
        ] = []  # [ {"src": A, "rel": R, "dst": B, "ts": T, "weight": W} ]
        self.history_limit = history_size
        self.logic_rules: List[Dict[str, Any]] = []
        self.decay_rate = 0.05  # 每秒衰减率

    def _publish_event(self, topic: str, payload: Dict[str, Any]) -> None:
        try:
            event_bus.publish(topic, payload, sender="KnowledgeGraph")
        except Exception as exc:
            logger.debug("Knowledge graph event publish failed: %s", exc, exc_info=True)

    def add_triplet(self, subj: str, pred: str, obj: str):
        """注入一个新的语义三元组"""
        self.nodes.add(subj)
        self.nodes.add(obj)

        edge = {
            "src": subj,
            "rel": pred,
            "dst": obj,
            "timestamp": time.time(),
            "weight": 1.0,  # 初始权重
        }

        self.edges.append(edge)

        # 维持滑动窗口
        if len(self.edges) > self.history_limit:
            self.edges.pop(0)

        # 触发即时逻辑审计
        self._audit_logic(edge)

    def _audit_logic(self, new_edge: Dict[str, Any]):
        """逻辑审计内核：发现违规三元组关系"""
        # 模拟审计规则：(Unauthorized_Person, Access, Danger_Zone)
        src = new_edge["src"].lower()
        rel = new_edge["rel"].lower()
        dst = new_edge["dst"].lower()

        if "unauthorized" in src and "danger" in dst:
            self._publish_event(
                "SYS_ALARM",
                {
                    "level": "critical",
                    "msg": f"🚨 [Logic Audit] Violation: {src} -> {rel} -> {dst}",
                },
            )

        # 发布图谱更新至 UI
        self._publish_event(
            "KNOWLEDGE_GRAPH_SYNC",
            {
                "nodes": list(self.nodes),
                "edges": self.edges[-10:],  # 仅发送最近关系以降低带宽
            },
        )

    def _apply_time_decay(self):
        """🔴 深化：应用时序衰减算子与幽灵节点内存回收"""
        now = time.time()
        for edge in self.edges:
            dt = max(0.0, now - edge["timestamp"])
            edge["weight"] = max(0.0, 1.0 - (dt * self.decay_rate))

        # 清理权重接近 0 的废弃边
        self.edges = [e for e in self.edges if e["weight"] > 0.1]

        # 🔴 [品控级防漏修复] 必须同步清理不再被任何边引用的孤立节点，防止长期运行内存无限泄漏
        active_nodes = set()
        for edge in self.edges:
            active_nodes.add(edge["src"])
            active_nodes.add(edge["dst"])
        self.nodes = active_nodes

    def trace_cause(self, target_node: str) -> List[Dict[str, Any]]:
        """🔴 深化：因果发现与根因溯源 (修复无向有环图无限递归死锁漏洞)"""
        path = []
        visited_nodes = set()
        visited_edges = set()  # 增加边访问记录，防止多重环路中的死循环

        def dfs(node):
            if node in visited_nodes:
                return
            visited_nodes.add(node)
            # 查找导致该节点状态的所有前置关系 (dst == node 的边)
            causes = [e for e in self.edges if e["dst"] == node]
            for c in sorted(causes, key=lambda x: x["timestamp"], reverse=True):
                # 针对边的唯一哈希或指纹进行去重，防止 A<->B 的双向关系将 DFS 拖死
                edge_id = f"{c['src']}-{c['rel']}-{c['dst']}-{c['timestamp']}"
                if edge_id in visited_edges:
                    continue
                visited_edges.add(edge_id)
                path.append(c)
                dfs(c["src"])

        dfs(target_node)
        return path

    def get_current_graph(self) -> Dict[str, Any]:
        """获取当前活跃的拓扑数据 (支持衰减权重过滤)"""
        self._apply_time_decay()
        return {
            "nodes": [{"id": n, "label": n} for n in list(self.nodes)],
            "links": [
                {
                    "source": e["src"],
                    "target": e["dst"],
                    "label": e["rel"],
                    "weight": e["weight"],
                }
                for e in self.edges
            ],
        }
