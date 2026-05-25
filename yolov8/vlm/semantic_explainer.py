#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义自解释引擎 (Semantic Explainer Engine)
将知识图谱的复杂逻辑链路转译为人类可理解的自然语言描述。
"""

from typing import Dict, List, Any, Optional
import time

class SemanticExplainer:
    """逻辑决策自解释内核"""
    
    def __init__(self):
        self.explanation_history: List[Dict[str, Any]] = []

    def generate_explanation(self, causal_chain: List[Dict[str, Any]], confidence: float) -> str:
        """
        基于因果链生成人类可理解的自然语言解释
        """
        if not causal_chain:
            return "系统观察到常规场景，暂无异常逻辑触发。"
            
        steps = []
        for i, link in enumerate(causal_chain):
            src = link.get("src", "未知实体")
            rel = link.get("rel", "关联")
            dst = link.get("dst", "目标")
            steps.append(f"识别到 {src} 正在对 {dst} 执行 {rel} 操作")
            
        explanation = "因为 " + "，且 ".join(steps)
        explanation += f"。基于此逻辑链，我有 {confidence*100:.1f}% 的把握判定当前存在违规风险。"
        
        self.explanation_history.append({
            "text": explanation,
            "ts": time.time(),
            "chain_len": len(causal_chain)
        })
        
        return explanation

    def get_explanation_log(self) -> List[Dict[str, Any]]:
        """获取系统自省日志"""
        return self.explanation_history[-10:]

# 全局单例
semantic_explainer = SemanticExplainer()
