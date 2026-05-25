#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Triplet Attention 注意力机制实现

特点：
- 三重注意力机制（宽度、高度、通道三个维度）
- 通过旋转操作和残差变换建立维度间的依赖关系
- 计算高效，参数量少
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZPool(nn.Module):
    """Z-Pool 操作：平均池化和最大池化的拼接"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            torch.max(x, 1)[0].unsqueeze(1),
            torch.mean(x, 1).unsqueeze(1)
        ], dim=1)


class TripletAttention(nn.Module):
    """三重注意力模块"""
    def __init__(self, channels: int, no_spatial: bool = False) -> None:
        super().__init__()
        self.no_spatial = no_spatial
        self.z_pool = ZPool()
        
        # 通道注意力（C维）
        self.conv_c = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm2d(1)
        )
        
        if not no_spatial:
            # 空间注意力（H维和W维）
            self.conv_h = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=(1, 7), stride=1, padding=(0, 3), bias=False),
                nn.BatchNorm2d(1)
            )
            self.conv_w = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=(7, 1), stride=1, padding=(3, 0), bias=False),
                nn.BatchNorm2d(1)
            )
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力（C维）
        x_c = self.z_pool(x)
        x_c = self.conv_c(x_c)
        x_c = self.sigmoid(x_c)
        x_c = x * x_c
        
        if not self.no_spatial:
            # 高度注意力（H维）
            x_h = x.permute(0, 2, 1, 3).contiguous()
            x_h = self.z_pool(x_h)
            x_h = self.conv_h(x_h)
            x_h = self.sigmoid(x_h)
            x_h = x_h.permute(0, 2, 1, 3).contiguous()
            x_c = x_c * x_h
            
            # 宽度注意力（W维）
            x_w = x.permute(0, 3, 2, 1).contiguous()
            x_w = self.z_pool(x_w)
            x_w = self.conv_w(x_w)
            x_w = self.sigmoid(x_w)
            x_w = x_w.permute(0, 3, 2, 1).contiguous()
            x_c = x_c * x_w
        
        return x_c


class TripletBlock(nn.Module):
    """Triplet Attention 块"""
    def __init__(self, channels: int, no_spatial: bool = False) -> None:
        super().__init__()
        self.triplet_attention = TripletAttention(channels, no_spatial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.triplet_attention(x)


def register_attention(
    model: Any,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    为 YOLO 模型注册 Triplet Attention 模块
    
    Args:
        model: YOLO 模型实例
        layer_indices: 自定义层索引列表，如 [5, 7, 9]。如果为None，使用默认值 [5, 7, 9]
        logger: 日志记录器
    """
    from yolov8.attention_modules.attention_utils import register_attention_to_layers
    
    register_attention_to_layers(
        model=model,
        attention_block_class=TripletBlock,
        attention_name="Triplet",
        default_indices=[5, 7, 9],
        layer_indices=layer_indices,
        logger=logger
    )


__all__ = ["register_attention", "TripletBlock"]
