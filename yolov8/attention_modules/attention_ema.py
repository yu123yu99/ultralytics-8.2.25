#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EMA 注意力机制实现（Efficient Multi-scale Attention）

特点：
- 高效的多尺度注意力机制
- 结合通道注意力和空间注意力
- 使用分组卷积提高效率
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class EMABlock(nn.Module):
    """EMA 注意力模块。"""

    def __init__(self, channels: int, reduction: int = 16, groups: int = 2) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.groups = groups

        # 多尺度分支
        self.conv1 = nn.Conv2d(
            channels, channels // reduction, kernel_size=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels // reduction)

        # 分组卷积实现多尺度
        self.conv2 = nn.Conv2d(
            channels // reduction,
            channels // reduction,
            kernel_size=3,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels // reduction)

        self.conv3 = nn.Conv2d(
            channels // reduction, channels, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(channels)

        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # 空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力分支
        # 全局平均池化
        avg_out = F.adaptive_avg_pool2d(x, 1)
        # 多尺度处理
        y = self.conv1(avg_out)
        y = self.bn1(y)
        y = self.act(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.act(y)
        y = self.conv3(y)
        y = self.bn3(y)
        y = self.sigmoid(y)

        # 通道注意力
        x = x * y

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        spatial = self.spatial_conv(spatial)
        spatial = self.spatial_sigmoid(spatial)

        return x * spatial


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 EMA 注意力模块。

    实现方式：
    - 选取若干中间层（默认：索引 5, 7, 9，如存在）；
    - 为这些层创建 EMABlock 子模块，并注册 forward hook；
    - 前向时将输出通过 EMABlock 重新加权。

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [5, 7, 9]。如果为None，使用默认值 [5, 7, 9]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=EMABlock,
        attention_name="EMA",
        default_indices=[5, 7, 9],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "EMABlock"]
