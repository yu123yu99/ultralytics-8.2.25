#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Criss-Cross Attention 注意力机制实现

特点：
- 十字交叉注意力机制
- 轻量级的非局部注意力
- 通过十字交叉操作捕获长距离依赖
- 计算效率高
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrissCrossAttention(nn.Module):
    """十字交叉注意力模块"""
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.channels = channels
        self.reduced_channels = reduced_channels
        
        # Query, Key 变换
        self.query_conv = nn.Conv2d(channels, reduced_channels, 1, bias=False)
        self.key_conv = nn.Conv2d(channels, reduced_channels, 1, bias=False)
        self.value_conv = nn.Conv2d(channels, channels, 1, bias=False)
        
        # 输出变换
        self.output_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        
        self.softmax = nn.Softmax(dim=-1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        
        # Query, Key, Value
        query = self.query_conv(x)  # (B, C', H, W)
        key = self.key_conv(x)  # (B, C', H, W)
        value = self.value_conv(x)  # (B, C, H, W)
        
        # 水平方向注意力
        query_h = query.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h)  # (B*W, C', H)
        key_h = key.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h)  # (B*W, C', H)
        attention_h = torch.bmm(query_h.transpose(1, 2), key_h)  # (B*W, H, H)
        attention_h = self.softmax(attention_h)
        value_h = value.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h)  # (B*W, C, H)
        out_h = torch.bmm(value_h, attention_h.transpose(1, 2))  # (B*W, C, H)
        out_h = out_h.view(b, w, -1, h).permute(0, 2, 3, 1).contiguous()  # (B, C, H, W)
        
        # 垂直方向注意力
        query_v = query.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w)  # (B*H, C', W)
        key_v = key.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w)  # (B*H, C', W)
        attention_v = torch.bmm(query_v.transpose(1, 2), key_v)  # (B*H, W, W)
        attention_v = self.softmax(attention_v)
        value_v = value.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w)  # (B*H, C, W)
        out_v = torch.bmm(value_v, attention_v.transpose(1, 2))  # (B*H, C, W)
        out_v = out_v.view(b, h, -1, w).permute(0, 2, 1, 3).contiguous()  # (B, C, H, W)
        
        # 组合
        out = out_h + out_v
        out = self.output_conv(out)
        out = self.bn(out)
        
        # 残差连接
        return x + self.gamma * out


class CrissCrossBlock(nn.Module):
    """Criss-Cross Attention 块"""
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        self.crisscross_attention = CrissCrossAttention(channels, reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.crisscross_attention(x)


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 Criss-Cross Attention 模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [7, 9, 11]。如果为None，使用默认值 [7, 9, 11]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=CrissCrossBlock,
        attention_name="CrissCross",
        default_indices=[7, 9, 11],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "CrissCrossBlock"]
