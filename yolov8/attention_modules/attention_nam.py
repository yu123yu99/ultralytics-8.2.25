#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NAM 注意力机制实现（Normalization-based Attention Module）

特点：
- 基于归一化的注意力模块
- 使用 BatchNorm 的缩放因子作为注意力权重
- 轻量级，计算效率高
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """通道注意力（基于归一化）"""
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.bn = nn.BatchNorm2d(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_out = self.fc(self.max_pool(x))
        avg_out = self.fc(self.avg_pool(x))
        out = max_out + avg_out
        # 使用 BatchNorm 的缩放因子
        out = self.bn(out)
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力（基于归一化）"""
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        out = self.bn(out)
        return self.sigmoid(out)


class NAMBlock(nn.Module):
    """NAM 注意力模块"""
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        x = x * self.channel_attention(x)
        # 空间注意力
        x = x * self.spatial_attention(x)
        return x


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 NAM 注意力模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [3, 5, 7]。如果为None，使用默认值 [3, 5, 7]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=NAMBlock,
        attention_name="NAM",
        default_indices=[3, 5, 7],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "NAMBlock"]
