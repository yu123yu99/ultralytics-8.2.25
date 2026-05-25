#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAM 注意力机制实现（Global Attention Mechanism）

特点：
- 全局注意力机制
- 结合通道注意力和空间注意力
- 通过减少信息减少和放大全局交互表示来提高深度神经网络的性能
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_out = self.conv(x_cat)
        return self.sigmoid(x_out)


class GAMBlock(nn.Module):
    """GAM 注意力模块"""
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
    为 YOLO 模型注册 GAM 注意力模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [6, 8, 10]。如果为None，使用默认值 [6, 8, 10]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=GAMBlock,
        attention_name="GAM",
        default_indices=[6, 8, 10],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "GAMBlock"]
