#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ECA 注意力机制实现（Efficient Channel Attention）

特点：
- 比 SE 更高效，无需降维操作
- 使用一维卷积实现通道注意力
- 自适应卷积核大小
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging
import math

import torch
import torch.nn as nn


class ECABlock(nn.Module):
    """ECA 注意力模块。"""

    def __init__(self, channels: int, k_size: Optional[int] = None) -> None:
        super().__init__()
        # 自适应计算卷积核大小
        if k_size is None:
            k_size = int(abs((math.log(channels, 2) + 1) / 2))
            k_size = k_size if k_size % 2 else k_size + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 全局平均池化
        y = self.avg_pool(x)
        # 转换为 (N, C, 1, 1) -> (N, 1, C)
        y = y.squeeze(-1).transpose(-1, -2)
        # 一维卷积
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        # 生成注意力权重
        y = self.sigmoid(y)
        return x * y


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 ECA 注意力模块。

    实现方式：
    - 选取若干中间层（默认：索引 3, 5, 7，如存在）；
    - 为这些层创建 ECABlock 子模块，并注册 forward hook；
    - 前向时将输出通过 ECABlock 重新加权。

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [3, 5, 7]。如果为None，使用默认值 [3, 5, 7]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=ECABlock,
        attention_name="ECA",
        default_indices=[3, 5, 7],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "ECABlock"]
