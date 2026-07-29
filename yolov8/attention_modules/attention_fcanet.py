#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FcaNet 注意力机制实现（Frequency Channel Attention）

特点：
- 频域通道注意力
- 使用DCT（离散余弦变换）在频域进行特征提取
- 比传统SE更有效，捕获更多信息
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_dct_weights(
    height: int, width: int, channels: int, freq_sel_method: str = "top16"
) -> torch.Tensor:
    """生成DCT权重"""

    def get_freq_indices(method: str) -> List[int]:
        supported_methods = [
            "top1",
            "top2",
            "top4",
            "top8",
            "top16",
            "top32",
            "bot1",
            "bot2",
            "bot4",
            "bot8",
            "bot16",
            "bot32",
            "low1",
            "low2",
            "low4",
            "low8",
            "low16",
            "low32",
        ]
        if method not in supported_methods:
            raise ValueError(f"不支持的频率选择方法: {method}")
        num_freq = int(method[3:])
        if "top" in method:
            all_indices = [(h * width + w) for h in range(height) for w in range(width)]
            indices = all_indices[:num_freq]
        elif "bot" in method:
            all_indices = [(h * width + w) for h in range(height) for w in range(width)]
            indices = all_indices[-num_freq:]
        elif "low" in method:
            if height != width:
                raise ValueError("low frequency selection requires a square feature map")
            diagonal_indices = [(h * width + h) for h in range(height)]
            indices = diagonal_indices[:num_freq]
        return indices

    dct_weights = torch.zeros(channels, height, width)
    indices = get_freq_indices(freq_sel_method)
    for flat_idx in indices:
        h_idx = flat_idx // width
        w_idx = flat_idx % width
        for c in range(channels):
            dct_weights[c, h_idx, w_idx] = math.cos(
                math.pi * h_idx * (2 * h_idx + 1) / (2 * height)
            ) * math.cos(math.pi * w_idx * (2 * w_idx + 1) / (2 * width))
    return dct_weights


class FcaBlock(nn.Module):
    """FcaNet 注意力模块"""

    def __init__(
        self, channels: int, reduction: int = 16, freq_sel_method: str = "top16"
    ) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))
        self.reduction = reduction
        self.channels = channels

        # 获取DCT权重
        height, width = 7, 7  # 默认大小，实际会根据输入调整
        dct_weights = get_dct_weights(height, width, channels, freq_sel_method)
        self.register_buffer("dct_weights", dct_weights.unsqueeze(0))

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()

        # 调整DCT权重大小以匹配输入
        if h != self.dct_weights.size(2) or w != self.dct_weights.size(3):
            dct_weights = F.interpolate(
                self.dct_weights, size=(h, w), mode="bilinear", align_corners=False
            )
        else:
            dct_weights = self.dct_weights

        # 频域特征提取
        x_pooled = x * dct_weights
        x_pooled = x_pooled.view(b, c, -1).sum(dim=2) / (h * w)

        # 通道注意力
        y = self.fc(x_pooled).view(b, c, 1, 1)
        return x * y


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 FcaNet 注意力模块

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [6, 8, 10]。如果为None，使用默认值 [6, 8, 10]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=FcaBlock,
        attention_name="FcaNet",
        default_indices=[6, 8, 10],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "FcaBlock"]
