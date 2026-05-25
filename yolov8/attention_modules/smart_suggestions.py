#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能建议生成器

功能：
- 基于历史训练结果动态生成建议方案
- 分析配置性能，推荐最优组合
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any
import logging
from collections import defaultdict

try:
    from yolov8.attention_modules.config_history import get_config_history
    HISTORY_AVAILABLE = True
except ImportError:
    HISTORY_AVAILABLE = False


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def analyze_history_performance(
    history_manager=None,
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    分析历史配置的性能
    
    Args:
        history_manager: 配置历史管理器
        logger: 日志记录器
    
    Returns:
        性能分析结果
    """
    logger = _ensure_logger(logger)
    
    if not HISTORY_AVAILABLE or history_manager is None:
        return {}
    
    try:
        history = history_manager.get_history()
        
        if not history:
            return {}
        
        # 统计各配置的性能
        config_performance = defaultdict(list)
        module_performance = defaultdict(list)
        combination_performance = defaultdict(list)
        
        for entry in history:
            config = entry.get("config", {})
            metadata = entry.get("metadata", {})
            
            # 获取性能指标（如果有）
            mAP = metadata.get("mAP", 0)
            accuracy = metadata.get("accuracy", 0)
            params = metadata.get("parameters", 0)
            flops = metadata.get("flops", 0)
            
            # 计算综合得分（可以根据需要调整权重）
            score = mAP * 0.6 + accuracy * 0.3 - (params / 1e6) * 0.05 - (flops / 1e9) * 0.05
            
            modules = config.get("modules", [])
            combination = config.get("combination_type", "separate")
            
            # 记录配置性能
            config_key = f"{combination}_{','.join(sorted(modules))}"
            config_performance[config_key].append(score)
            
            # 记录模块性能
            for module in modules:
                module_performance[module].append(score)
            
            # 记录组合类型性能
            combination_performance[combination].append(score)
        
        # 计算平均性能
        avg_config_perf = {
            k: sum(v) / len(v) for k, v in config_performance.items() if v
        }
        avg_module_perf = {
            k: sum(v) / len(v) for k, v in module_performance.items() if v
        }
        avg_combination_perf = {
            k: sum(v) / len(v) for k, v in combination_performance.items() if v
        }
        
        return {
            "config_performance": avg_config_perf,
            "module_performance": avg_module_perf,
            "combination_performance": avg_combination_perf,
            "total_configs": len(history)
        }
        
    except Exception as e:
        logger.warning(f"分析历史性能失败: {e}")
        return {}


def generate_smart_suggestions(
    current_config: Optional[Dict[str, Any]] = None,
    history_manager=None,
    logger: Optional[logging.Logger] = None
) -> List[Dict[str, Any]]:
    """
    基于历史训练结果生成智能建议
    
    Args:
        current_config: 当前配置
        history_manager: 配置历史管理器
        logger: 日志记录器
    
    Returns:
        建议方案列表
    """
    logger = _ensure_logger(logger)
    
    suggestions = []
    
    # 分析历史性能
    performance_data = analyze_history_performance(history_manager, logger)
    
    if not performance_data or performance_data.get("total_configs", 0) < 3:
        # 如果历史数据不足，返回默认建议
        return _get_default_suggestions(current_config)
    
    module_perf = performance_data.get("module_performance", {})
    combination_perf = performance_data.get("combination_performance", {})
    config_perf = performance_data.get("config_performance", {})
    
    # 方案1：基于最佳性能模块
    if module_perf:
        best_modules = sorted(module_perf.items(), key=lambda x: x[1], reverse=True)[:3]
        best_combination = max(combination_perf.items(), key=lambda x: x[1])[0] if combination_perf else "serial"
        
        suggestions.append({
            "name": "历史最佳性能方案",
            "description": "基于历史训练结果，选择表现最好的注意力模块组合",
            "config": {
                "modules": [m[0] for m in best_modules],
                "combination_type": best_combination,
                "layers": [4, 6, 8],
                "fusion": "add" if best_combination == "parallel" else None
            },
            "advantages": [
                f"基于 {performance_data['total_configs']} 个历史配置分析",
                "使用历史表现最佳的模块组合",
                "经过实际训练验证"
            ],
            "confidence": "high"
        })
    
    # 方案2：平衡性能与效率
    if module_perf and len(module_perf) >= 2:
        # 选择性能好且参数量少的模块
        sorted_modules = sorted(module_perf.items(), key=lambda x: x[1], reverse=True)
        balanced_modules = [m[0] for m in sorted_modules[:2]]
        
        suggestions.append({
            "name": "平衡优化方案",
            "description": "在性能和效率之间取得平衡",
            "config": {
                "modules": balanced_modules,
                "combination_type": "serial",
                "layers": [4, 6, 8]
            },
            "advantages": [
                "性能与效率平衡",
                "基于历史数据分析",
                "适合大多数场景"
            ],
            "confidence": "medium"
        })
    
    # 方案3：高效轻量方案
    if module_perf:
        # 选择轻量级模块（这里简化处理，实际可以根据参数量判断）
        lightweight_modules = ["eca", "simam", "nam"]
        available_lightweight = [m for m in lightweight_modules if m in module_perf]
        
        if available_lightweight:
            suggestions.append({
                "name": "高效轻量方案",
                "description": "适合边缘设备和实时应用",
                "config": {
                    "modules": available_lightweight[:2],
                    "combination_type": "parallel",
                    "fusion": "add",
                    "layers": [4, 6, 8]
                },
                "advantages": [
                    "计算效率高",
                    "参数量少",
                    "适合实时应用"
                ],
                "confidence": "medium"
            })
    
    # 如果生成的建议少于3个，补充默认建议
    if len(suggestions) < 3:
        default_sugs = _get_default_suggestions(current_config)
        for sug in default_sugs:
            if len(suggestions) >= 3:
                break
            # 检查是否已存在类似建议
            if not any(s["name"] == sug["name"] for s in suggestions):
                suggestions.append(sug)
    
    return suggestions[:3]  # 最多返回3个建议


def _get_default_suggestions(current_config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """获取默认建议方案"""
    return [
        {
            "name": "高效轻量方案",
            "description": "适合边缘设备和实时应用，计算效率高",
            "config": {
                "modules": ["eca", "simam"],
                "combination_type": "parallel",
                "fusion": "add",
                "layers": [4, 6, 8]
            },
            "advantages": [
                "计算效率高，适合实时应用",
                "参数量少，内存占用低",
                "适合边缘设备部署"
            ],
            "confidence": "low"
        },
        {
            "name": "性能优化方案",
            "description": "追求最佳检测性能，适合高性能场景",
            "config": {
                "modules": ["cbam", "gam", "fcanet"],
                "combination_type": "serial",
                "layers": [6, 8, 10]
            },
            "advantages": [
                "检测性能优秀",
                "多尺度特征提取",
                "适合复杂场景"
            ],
            "confidence": "low"
        },
        {
            "name": "平衡方案",
            "description": "性能与效率的平衡，适合大多数场景",
            "config": {
                "modules": ["eca", "gam", "triplet"],
                "combination_type": "serial",
                "layers": [4, 6, 8]
            },
            "advantages": [
                "性能与效率平衡",
                "多维度特征提取",
                "适合通用场景"
            ],
            "confidence": "low"
        }
    ]


__all__ = [
    "analyze_history_performance",
    "generate_smart_suggestions",
]
