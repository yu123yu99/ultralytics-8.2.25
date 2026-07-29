#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CBAM 注意力机制实现（Convolutional Block Attention Module）

包含：
- 通道注意力 (Channel Attention)
- 空间注意力 (Spatial Attention)

实现目标：
- 仅依赖 PyTorch；
- 通过 forward hook 在若干 backbone 层加入 CBAM，不修改 YOLO 源码。
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        out = self.mlp(avg) + self.mlp(mx)
        w = self.sigmoid(out)
        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=padding, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg, mx], dim=1)
        w = self.sigmoid(self.conv(x_cat))
        return x * w


class CBAMBlock(nn.Module):
    def __init__(
        self, channels: int, reduction: int = 16, spatial_kernel: int = 7
    ) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 CBAM 注意力模块。

    - 默认对若干 deeper 层（例如 6, 8, 10）挂载 CBAM；
    - 这些层通常是骨干网络中较深的特征层，对检测效果影响较大。

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [6, 8, 10]。如果为None，使用默认值 [6, 8, 10]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=CBAMBlock,
        attention_name="CBAM",
        default_indices=[6, 8, 10],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "CBAMBlock"]
