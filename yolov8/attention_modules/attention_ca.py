#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CA 注意力机制实现（Coordinate Attention，简化版）

实现思路：
- 将通道注意力与空间位置信息结合；
- 使用高度方向和宽度方向的全局池化来编码坐标信息；
- 在 YOLO backbone 若干层挂载 CA Block。
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class CABlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # 保留 H，压缩 W
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 保留 W，压缩 H

        self.conv1 = nn.Conv2d(channels, reduction, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(reduction)
        self.act = nn.ReLU(inplace=True)

        self.conv_h = nn.Conv2d(reduction, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(reduction, channels, kernel_size=1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.size()

        # 沿宽度池化 (H x 1)
        x_h = self.pool_h(x)
        # 沿高度池化 (1 x W) —— 先转置为 (N, C, W, H) 再池化
        x_w = self.pool_w(x.transpose(2, 3))

        # 拼接并编码
        y = torch.cat([x_h, x_w], dim=2)  # (N, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # 拆分并生成两个注意力图
        x_h_att, x_w_att = torch.split(y, [h, w], dim=2)
        x_w_att = x_w_att.transpose(2, 3)

        a_h = self.sigmoid(self.conv_h(x_h_att))
        a_w = self.sigmoid(self.conv_w(x_w_att))

        return x * a_h * a_w


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 CA 注意力模块。

    - 默认对高层特征层（例如 8, 10, 12）挂载 CA；
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [8, 10, 12]。如果为None，使用默认值 [8, 10, 12]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=CABlock,
        attention_name="CA",
        default_indices=[8, 10, 12],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "CABlock"]

