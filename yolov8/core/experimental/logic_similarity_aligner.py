#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逻辑指纹对齐中枢 (Logic Similarity Aligner)
将知识图谱的因果路径转化为拓扑指纹，实现针对特定违规模式的快速匹配。
"""

from typing import Dict, List, Any

from yolov8.utils.common.hashing import hash_text


class LogicSimilarityAligner:
    """逻辑路径特征对齐系统"""

    def __init__(self):
        self.pattern_library: Dict[str, int] = {}

    def extract_fingerprint(self, causal_path: List[Dict[str, str]]) -> str:
        """
        将结构化因果路径提取为唯一的逻辑指纹
        格式：src-rel-dst|src2-rel2-dst2
        """
        path_str = "|".join(
            f"{link['src']}-{link['rel']}-{link['dst']}" for link in causal_path
        )
        fingerprint = hash_text(path_str)

        # 记录模式频率
        self.pattern_library[fingerprint] = self.pattern_library.get(fingerprint, 0) + 1
        return fingerprint

    def find_similar_patterns(
        self, target_fingerprint: str, threshold: float = 0.8
    ) -> List[str]:
        """
        寻找拓扑结构相似的其他逻辑模式 (模拟数据实现)
        """
        # 实际实现中计算图的编辑距离或特征向量距离
        similar_ids = [
            k for k in self.pattern_library.keys() if k != target_fingerprint
        ]
        return similar_ids[:3]

    def get_pattern_analytics(self) -> Dict[str, Any]:
        """获取全场逻辑模式聚类分析数据"""
        return {
            "distinct_patterns": len(self.pattern_library),
            "high_risk_frequency": list(self.pattern_library.values())[:5],
        }


# 全局单例
logic_aligner = LogicSimilarityAligner()
