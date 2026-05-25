#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSA 注意力机制实现（Polarized Self-Attention）

特点：
- 极化自注意力机制
- 将通道注意力和空间注意力分离并并行处理
- 通过极化操作提高特征表示能力
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class PSABlock(nn.Module):
    """PSA 注意力模块"""
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        
        # 通道注意力分支
        self.channel_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # 空间注意力分支
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        channel_att = self.channel_conv(x)
        x_channel = x * channel_att
        
        # 空间注意力
        spatial_att = self.spatial_conv(x)
        x_spatial = x * spatial_att
        
        # 组合
        return x_channel + x_spatial


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 PSA 注意力模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [6, 8, 10]。如果为None，使用默认值 [6, 8, 10]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=PSABlock,
        attention_name="PSA",
        default_indices=[6, 8, 10],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "PSABlock"]
