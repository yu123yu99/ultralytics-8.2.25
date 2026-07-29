#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SKNet 注意力机制实现（Selective Kernel Networks）

特点：
- 选择性核网络
- 自适应选择不同大小的卷积核
- 多尺度特征提取，提高模型表达能力
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn


class SKConv(nn.Module):
    """SK 卷积模块"""

    def __init__(
        self,
        channels: int,
        M: int = 2,
        G: int = 32,
        r: int = 16,
        stride: int = 1,
        L: int = 32,
    ) -> None:
        super().__init__()
        d = max(int(channels / r), L)
        self.M = M
        self.channels = channels
        self.convs = nn.ModuleList([])

        # 多个不同大小的卷积核
        for i in range(M):
            kernel_size = 3 + 2 * i
            padding = (kernel_size - 1) // 2
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size,
                        stride,
                        padding,
                        groups=G,
                        bias=False,
                    ),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                )
            )

        # 全局池化
        self.gap = nn.AdaptiveAvgPool2d(1)
        # 特征融合
        self.fc = nn.Sequential(
            nn.Conv2d(channels, d, 1, bias=False),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),
        )
        # 注意力权重生成
        self.fcs = nn.ModuleList([])
        for _ in range(M):
            self.fcs.append(nn.Conv2d(d, channels, 1, bias=False))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)

        # 多分支特征提取
        feats = [conv(x) for conv in self.convs]
        feats = torch.cat(feats, dim=1)
        feats = feats.view(
            batch_size, self.M, self.channels, feats.size(2), feats.size(3)
        )

        # 全局池化
        U = sum(feats)
        S = self.gap(U)
        Z = self.fc(S)

        # 生成注意力权重
        attention_vectors = [fc(Z) for fc in self.fcs]
        attention_vectors = torch.cat(attention_vectors, dim=1)
        attention_vectors = attention_vectors.view(
            batch_size, self.M, self.channels, 1, 1
        )
        attention_vectors = self.softmax(attention_vectors)

        # 加权融合
        V = (feats * attention_vectors).sum(dim=1)
        return V


class SKBlock(nn.Module):
    """SKNet 注意力块"""

    def __init__(self, channels: int, M: int = 2, G: int = 32, r: int = 16) -> None:
        super().__init__()
        self.sk_conv = SKConv(channels, M, G, r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sk_conv(x)


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    为 YOLO 模型注册 SKNet 注意力模块

    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [5, 7, 9]。如果为None，使用默认值 [5, 7, 9]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers

    register_attention_to_layers(
        model=model,
        attention_block_class=SKBlock,
        attention_name="SKNet",
        default_indices=[5, 7, 9],
        layer_indices=layer_indices,
        logger=logger,
    )


__all__ = ["register_attention", "SKBlock"]
