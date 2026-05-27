#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制组合器

支持三种组合方式：
1. 串行堆叠（Serial Stacking）：按顺序排列不同的注意力模块
2. 并行组合（Parallel Combination）：同时送入多个注意力分支，最后融合
3. 嵌套集成（Nested Integration）：在一个模块内嵌入另一种注意力
"""

from __future__ import annotations

from typing import Optional, Any, List, Dict, Union
import logging
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class SerialAttentionStack(nn.Module):
    """串行堆叠注意力模块"""
    def __init__(self, attention_modules: List[nn.Module]) -> None:
        super().__init__()
        self.attention_modules = nn.ModuleList(attention_modules)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for att_module in self.attention_modules:
            x = att_module(x)
        return x


class ParallelAttentionCombiner(nn.Module):
    """并行组合注意力模块"""
    def __init__(self, attention_modules: List[nn.Module], fusion: str = 'add', channels: int = 256) -> None:
        super().__init__()
        if not attention_modules:
            raise ValueError("attention_modules must not be empty")
        if fusion not in {"add", "concat"}:
            raise ValueError("fusion must be 'add' or 'concat'")

        self.attention_modules = nn.ModuleList(attention_modules)
        self.fusion = fusion  # 'add' or 'concat'
        self.channels = channels
        
        if fusion == 'concat':
            # 如果使用拼接，需要添加融合层
            # 并行组合时，所有模块输出通道数应该相同（都是channels）
            total_channels = channels * len(attention_modules)
            self.fusion_conv = nn.Conv2d(
                total_channels,
                channels,
                kernel_size=1,
                bias=False
            )
            self.bn = nn.BatchNorm2d(channels)
            self.act = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for att_module in self.attention_modules:
            outputs.append(att_module(x))
        
        if self.fusion == 'add':
            # 相加融合
            result = outputs[0]
            for output in outputs[1:]:
                result = result + output
        else:
            # 拼接融合
            result = torch.cat(outputs, dim=1)
            result = self.fusion_conv(result)
            result = self.bn(result)
            result = self.act(result)
        
        return result


class NestedAttentionModule(nn.Module):
    """嵌套集成注意力模块"""
    def __init__(self, outer_attention: nn.Module, inner_attention: nn.Module) -> None:
        super().__init__()
        self.outer_attention = outer_attention
        self.inner_attention = inner_attention
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先应用外层注意力
        x = self.outer_attention(x)
        # 在内层应用内层注意力
        x = self.inner_attention(x)
        return x


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def create_attention_module(module_name: str, channels: int, logger: Optional[logging.Logger] = None) -> Optional[nn.Module]:
    """
    创建单个注意力模块
    
    Args:
        module_name: 注意力机制名称，如 "se", "cbam" 等
        channels: 输入通道数
        logger: 日志记录器
    
    Returns:
        创建的注意力模块实例，如果创建失败返回None
    """
    logger = _ensure_logger(logger)
    module_map = {
        "se": ("attention_se", "SEBlock"),
        "cbam": ("attention_cbam", "CBAMBlock"),
        "ca": ("attention_ca", "CABlock"),
        "eca": ("attention_eca", "ECABlock"),
        "simam": ("attention_simam", "SimAMBlock"),
        "ema": ("attention_ema", "EMABlock"),
        "gam": ("attention_gam", "GAMBlock"),
        "bam": ("attention_bam", "BAMBlock"),
        "triplet": ("attention_triplet", "TripletBlock"),
        "nam": ("attention_nam", "NAMBlock"),
        "shuffle": ("attention_shuffle", "ShuffleBlock"),
        "psa": ("attention_psa", "PSABlock"),
        "sknet": ("attention_sknet", "SKBlock"),
        "fcanet": ("attention_fcanet", "FcaBlock"),
        "nonlocal": ("attention_nonlocal", "NonLocalBlock"),
        "crisscross": ("attention_crisscross", "CrissCrossBlock"),
    }
    
    if module_name.lower() not in module_map:
        logger.warning(f"未知的注意力机制: {module_name}")
        return None
    
    try:
        mod_path, class_name = module_map[module_name.lower()]
        mod = importlib.import_module(f"yolov8.attention_modules.{mod_path}")
        att_class = getattr(mod, class_name)
        return att_class(channels)
    except Exception as e:
        logger.warning(f"创建注意力模块 {module_name} 失败: {e}")
        return None


def create_combined_attention(
    channels: int,
    attention_list: List[str],
    combination_type: str = "serial",
    fusion: str = "add",
    logger: Optional[logging.Logger] = None
) -> Optional[nn.Module]:
    """
    创建组合注意力模块
    
    Args:
        channels: 输入通道数
        attention_list: 注意力机制名称列表，如 ["se", "cbam"]
        combination_type: 组合类型，"serial", "parallel", 或 "nested"
        fusion: 并行组合时的融合方式，"add" 或 "concat"
        logger: 日志记录器
    
    Returns:
        组合后的注意力模块
    """
    logger = _ensure_logger(logger)
    
    if not attention_list:
        logger.warning("注意力机制列表为空")
        return None
    
    # 创建各个注意力模块
    attention_modules = []
    for att_name in attention_list:
        att_module = create_attention_module(att_name, channels, logger)
        if att_module is not None:
            attention_modules.append(att_module)
    
    if not attention_modules:
        logger.warning("未能创建任何注意力模块")
        return None
    
    # 根据组合类型创建组合模块
    if combination_type.lower() == "serial":
        logger.info(f"创建串行堆叠注意力: {' -> '.join(attention_list)}")
        return SerialAttentionStack(attention_modules)
    
    elif combination_type.lower() == "parallel":
        logger.info(f"创建并行组合注意力: {' + '.join(attention_list)} (融合方式: {fusion})")
        try:
            return ParallelAttentionCombiner(attention_modules, fusion=fusion, channels=channels)
        except ValueError as e:
            logger.warning(f"创建并行组合注意力失败: {e}")
            return None
    
    elif combination_type.lower() == "nested":
        if len(attention_modules) != 2:
            logger.warning("嵌套集成需要恰好2个注意力模块，使用前两个")
        logger.info(f"创建嵌套集成注意力: {attention_list[0]} 嵌套 {attention_list[1] if len(attention_list) > 1 else attention_list[0]}")
        return NestedAttentionModule(
            attention_modules[0],
            attention_modules[1] if len(attention_modules) > 1 else attention_modules[0]
        )
    
    else:
        logger.warning(f"未知的组合类型: {combination_type}，使用串行堆叠")
        return SerialAttentionStack(attention_modules)


__all__ = [
    "SerialAttentionStack",
    "ParallelAttentionCombiner",
    "NestedAttentionModule",
    "create_combined_attention",
    "create_attention_module",
]
