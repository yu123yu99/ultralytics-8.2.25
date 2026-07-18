#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制分析器

功能：
- 计算注意力机制的参数量、FLOPs
- 分析注意力机制对模型性能的影响
- 提供性能对比工具
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple
import logging
import torch
import torch.nn as nn

try:
    from thop import profile
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def count_parameters(module: nn.Module) -> int:
    """计算模块的参数量"""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def count_flops(module: nn.Module, input_shape: Tuple[int, ...] = (1, 256, 64, 64)) -> float:
    """计算模块的FLOPs（需要thop库）"""
    if not THOP_AVAILABLE:
        return 0.0
    
    try:
        dummy_input = torch.randn(*input_shape)
        flops, _ = profile(module, inputs=(dummy_input,), verbose=False)
        return flops / 1e9  # 转换为GFLOPs
    except Exception:
        return 0.0


def analyze_attention_module(
    attention_module: nn.Module,
    channels: int,
    input_shape: Tuple[int, ...] = (1, 256, 64, 64),
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    分析单个注意力模块
    
    Returns:
        包含参数量、FLOPs等信息的字典
    """
    logger = _ensure_logger(logger)
    
    try:
        # 创建模块实例
        att = attention_module(channels)
        
        # 计算参数量
        params = count_parameters(att)
        
        # 计算FLOPs
        flops = count_flops(att, input_shape)
        
        # 估算内存占用（粗略估算）
        # 假设输入是 (B, C, H, W)
        B, C, H, W = input_shape
        memory_mb = (params * 4) / (1024 * 1024)  # 假设float32，4字节/参数
        
        return {
            "parameters": params,
            "parameters_m": params / 1e6,  # 百万参数
            "flops_g": flops,  # GFLOPs
            "memory_mb": memory_mb,
            "channels": channels
        }
    except Exception as e:
        logger.warning(f"分析注意力模块失败: {e}")
        return {
            "parameters": 0,
            "parameters_m": 0.0,
            "flops_g": 0.0,
            "memory_mb": 0.0,
            "channels": channels
        }


def compare_attention_configs(
    configs: List[Dict[str, Any]],
    model_channels: Sequence[int] | None = None,
    logger: Optional[logging.Logger] = None
) -> List[Dict[str, Any]]:
    """
    对比多个注意力配置的性能
    
    Args:
        configs: 配置列表，每个配置包含 modules, combination_type 等
        model_channels: 模型各层的通道数
        logger: 日志记录器
    
    Returns:
        对比结果列表
    """
    logger = _ensure_logger(logger)
    channels_to_test = (256, 512, 1024) if model_channels is None else tuple(model_channels)
    
    results = []
    
    for config in configs:
        modules = config.get("modules", [])
        
        total_params = 0
        total_flops = 0.0
        total_memory = 0.0
        
        # 计算每个注意力机制的统计
        for module_name in modules:
            try:
                from yolov8.attention_modules.attention_combiner import create_attention_module
                
                # 对每个通道数计算
                for channels in channels_to_test:
                    att_module = create_attention_module(module_name, channels, logger)
                    if att_module:
                        stats = analyze_attention_module(
                            type(att_module),
                            channels,
                            logger=logger
                        )
                        total_params += stats["parameters"]
                        total_flops += stats["flops_g"]
                        total_memory += stats["memory_mb"]
            except Exception as e:
                logger.warning(f"分析模块 {module_name} 失败: {e}")
        
        results.append({
            "config": config,
            "total_parameters": total_params,
            "total_parameters_m": total_params / 1e6,
            "total_flops_g": total_flops,
            "total_memory_mb": total_memory
        })
    
    return results


__all__ = [
    "count_parameters",
    "count_flops",
    "analyze_attention_module",
    "compare_attention_configs",
]
