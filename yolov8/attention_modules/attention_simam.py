#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SimAM 注意力机制实现（Simple Attention Module）

特点：
- 无需参数的注意力机制
- 基于能量函数设计
- 计算效率高
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn


class SimAMBlock(nn.Module):
    """SimAM 注意力模块（无需参数）。"""

    def __init__(self, channels: int, e_lambda: float = 1e-4) -> None:
        super().__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()

        # 计算能量函数
        n = max(w * h - 1, 1)
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = (
            x_minus_mu_square
            / (
                4
                * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)
            )
            + 0.5
        )

        return x * self.activaton(y)


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 SimAM 注意力模块。

    实现方式：
    - 选取若干中间层（默认：索引 4, 6, 8，如存在）；
    - 为这些层创建 SimAMBlock 子模块，并注册 forward hook；
    - 前向时将输出通过 SimAMBlock 重新加权。

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [4, 6, 8]。如果为None，使用默认值 [4, 6, 8]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=SimAMBlock,
        attention_name="SimAM",
        default_indices=[4, 6, 8],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "SimAMBlock"]
