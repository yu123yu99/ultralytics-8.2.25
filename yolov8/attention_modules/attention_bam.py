#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BAM 注意力机制实现（Bottleneck Attention Module）

特点：
- 轻量级瓶颈注意力模块
- 结合通道注意力和空间注意力
- 计算效率高，适合实时应用
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelGate(nn.Module):
    """通道门控模块"""
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.mlp(y).view(b, c, 1, 1)
        return self.sigmoid(y)


class SpatialGate(nn.Module):
    """空间门控模块"""
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_out = self.conv(x_cat)
        return self.sigmoid(x_out)


class BAMBlock(nn.Module):
    """BAM 注意力模块"""
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel_gate = ChannelGate(channels, reduction)
        self.spatial_gate = SpatialGate(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        channel_att = self.channel_gate(x)
        # 空间注意力
        spatial_att = self.spatial_gate(x)
        # 组合注意力
        att = 1 + channel_att + spatial_att
        return x * att


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 BAM 注意力模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [4, 6, 8]。如果为None，使用默认值 [4, 6, 8]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=BAMBlock,
        attention_name="BAM",
        default_indices=[4, 6, 8],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "BAMBlock"]
