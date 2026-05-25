#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shuffle Attention 注意力机制实现

特点：
- 混洗注意力机制
- 将通道分组，每组内进行通道注意力和空间注意力
- 通过通道混洗实现组间信息交互
- 计算效率高
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """通道混洗操作"""
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    
    # 重塑为 (batch, groups, channels_per_group, height, width)
    x = x.view(batch_size, groups, channels_per_group, height, width)
    # 转置并重塑
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x


class ShuffleAttention(nn.Module):
    """混洗注意力模块"""
    def __init__(self, channels: int, groups: int = 2) -> None:
        super().__init__()
        assert channels % groups == 0, "channels must be divisible by groups"
        self.groups = groups
        self.channels = channels
        
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.gn = nn.GroupNorm(1, channels // groups)
        self.cweight = nn.Parameter(torch.ones(1, channels // groups, 1, 1))
        self.cbias = nn.Parameter(torch.zeros(1, channels // groups, 1, 1))
        self.sigmoid = nn.Sigmoid()
        
        # 空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, groups=1, bias=False)
        self.sweight = nn.Parameter(torch.ones(1, channels // groups, 1, 1))
        self.sbias = nn.Parameter(torch.zeros(1, channels // groups, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        x = x.view(b * self.groups, -1, h, w)  # (b*g, c//g, h, w)
        
        # 通道注意力
        x_avg = self.avg_pool(x)
        x_max = self.max_pool(x)
        x_avg = self.gn(x_avg)
        x_max = self.gn(x_max)
        x_avg = x_avg * self.cweight + self.cbias
        x_max = x_max * self.cweight + self.cbias
        x_cat = self.sigmoid(x_avg + x_max)
        x = x * x_cat
        
        # 空间注意力
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x_spatial = torch.cat([x_avg, x_max], dim=1)
        x_spatial = self.spatial_conv(x_spatial)
        x_spatial = x_spatial * self.sweight + self.sbias
        x_spatial = self.sigmoid(x_spatial)
        x = x * x_spatial
        
        # 通道混洗
        x = x.view(b, -1, h, w)
        x = channel_shuffle(x, self.groups)
        
        return x


class ShuffleBlock(nn.Module):
    """Shuffle Attention 块"""
    def __init__(self, channels: int, groups: int = 2) -> None:
        super().__init__()
        self.shuffle_attention = ShuffleAttention(channels, groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle_attention(x)


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 Shuffle Attention 模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [4, 6, 8]。如果为None，使用默认值 [4, 6, 8]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=ShuffleBlock,
        attention_name="Shuffle",
        default_indices=[4, 6, 8],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "ShuffleBlock"]
