#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-local 注意力机制实现

特点：
- 非局部注意力机制
- 捕获长距离依赖关系
- 通过自注意力机制建立全局特征关联
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class NonLocalBlock(nn.Module):
    """Non-local 注意力模块"""
    def __init__(self, channels: int, reduction: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        reduced_channels = channels // reduction
        
        # Query, Key, Value 变换
        self.query_conv = nn.Conv2d(channels, reduced_channels, 1, bias=False)
        self.key_conv = nn.Conv2d(channels, reduced_channels, 1, bias=False)
        self.value_conv = nn.Conv2d(channels, channels, 1, bias=False)
        
        # 输出变换
        self.output_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        
        # 缩放因子
        self.scale = (reduced_channels) ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        
        # Query, Key, Value
        query = self.query_conv(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, HW, C')
        key = self.key_conv(x).view(b, -1, h * w)  # (B, C', HW)
        value = self.value_conv(x).view(b, -1, h * w)  # (B, C, HW)
        
        # 计算注意力权重
        attention = torch.bmm(query, key) * self.scale  # (B, HW, HW)
        attention = F.softmax(attention, dim=-1)
        
        # 应用注意力
        out = torch.bmm(value, attention.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(b, c, h, w)
        
        # 输出变换
        out = self.output_conv(out)
        out = self.bn(out)
        
        # 残差连接
        return x + out


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 Non-local 注意力模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [7, 9, 11]。如果为None，使用默认值 [7, 9, 11]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=NonLocalBlock,
        attention_name="NonLocal",
        default_indices=[7, 9, 11],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "NonLocalBlock"]
