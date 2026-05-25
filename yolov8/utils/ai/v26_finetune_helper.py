#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv26 细粒度调优辅助工具

功能：
- 架构分析：分析 v26 骨干网络深度与通道分布
- 剪枝建议：基于 Flops 和参数量提供层剪枝建议
- 注意力推荐：针对 v26 特性推荐最优注意力组合（如 EMA+CA）
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class V26FinetuneHelper:
    """YOLOv26 专属调优助手"""

    @staticmethod
    def analyze_architecture(model: Any) -> Dict[str, Any]:
        """
        分析 YOLOv26 模型架构
        """
        results = {
            "total_layers": 0,
            "backbone_depth": 0,
            "bottlenecks": [],
            "attention_points": []
        }
        
        # 尝试获取模型内部结构
        nn_model = getattr(model, "model", model)
        if hasattr(nn_model, "model"):
            layers = nn_model.model
            results["total_layers"] = len(layers)
            
            # v26 通常在层索引 2, 4, 6, 8, 10 附近有较大的特征变化
            for i, m in enumerate(layers):
                m_type = m.__class__.__name__
                if "Conv" in m_type or "Bottleneck" in m_type:
                    results["backbone_depth"] += 1
                
                # 检测已挂载的注意力机制
                if hasattr(m, "combined_attention") or hasattr(m, "ca_block"):
                    results["attention_points"].append(i)
                    
        return results

    @staticmethod
    def get_pruning_suggestions(model: Any, target_flops_reduction: float = 0.2) -> List[int]:
        """
        提供剪枝方案建议
        Args:
            target_flops_reduction: 目标 Flops 减少百分比 (0.0 - 1.0)
        Returns:
            建议删除或替换的层索引列表
        """
        # 简化版逻辑：建议剪掉深层中参数量巨大的冗余 Bottleneck
        suggestions = []
        nn_model = getattr(model, "model", model)
        if hasattr(nn_model, "model"):
            layers = nn_model.model
            # v26 深层索引通常 > 15
            for i in range(15, len(layers)):
                if "C2" in layers[i].__class__.__name__ or "C3" in layers[i].__class__.__name__:
                    suggestions.append(i)
        
        return suggestions[:int(len(suggestions) * target_flops_reduction * 2)]

    @staticmethod
    def get_attention_recommendation(task: str = "detect") -> Dict[str, Any]:
        """
        根据任务类型推荐 YOLOv26 的注意力组合
        """
        recommendations = {
            "detect": {
                "modules": ["ema", "ca"],
                "combination_type": "serial",
                "layers": [4, 8, 12],
                "description": "EMA 捕捉多尺度特征，CA 在深层保留坐标信息，适合通用检测。"
            },
            "segment": {
                "modules": ["cbam", "eca"],
                "combination_type": "nested",
                "layers": [6, 10],
                "description": "嵌套模式有助于精细化边缘分割。"
            },
            "pose": {
                "modules": ["simam", "gam"],
                "combination_type": "parallel",
                "fusion": "add",
                "layers": [5, 9],
                "description": "并行模式增强关键点响应，平衡全局与局部特征。"
            }
        }
        return recommendations.get(task, recommendations["detect"])

def integrate_v26_optimization(model: Any, task: str = "detect"):
    """一键应用 YOLOv26 推荐优化"""
    helper = V26FinetuneHelper()
    rec = helper.get_attention_recommendation(task)
    
    logger.info(f"🚀 应用 YOLOv26 自动优化策略: {rec['description']}")
    
    # 这里可以调用 attention_modules.manager 来实际应用
    try:
        from yolov8.attention_modules.manager import apply_attention_from_config
        config = {"model.attention": rec}
        apply_attention_from_config(model, config, logger=logger)
    except Exception as e:
        logger.error(f"应用自动优化失败: {e}")
