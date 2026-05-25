#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SE 注意力机制实现（Squeeze-and-Excitation）

特点：
- 仅依赖 PyTorch（无额外第三方库）；
- 通过在 YOLO 模型的若干中间层挂载 SE Block 实现通道注意力；
- 不修改 Ultralytics YOLO 源码，只在运行时为部分模块增加子模块与前向钩子。
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """标准 SE 注意力模块。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, min(reduction, channels // 4))  # 简单防护
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduction, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w


def register_attention(
    model: Any, 
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 SE 注意力模块。

    实现方式：
    - 选取若干中间层（默认：索引 2, 4, 6，如存在）；
    - 为这些层创建 SEBlock 子模块，并注册 forward hook；
    - 前向时将输出通过 SEBlock 重新加权。
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [2, 4, 6]。如果为None，使用默认值 [2, 4, 6]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=SEBlock,
        attention_name="SE",
        default_indices=[2, 4, 6],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "SEBlock"]

