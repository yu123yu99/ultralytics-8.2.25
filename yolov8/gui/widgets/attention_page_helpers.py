#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AttentionPage 的辅助常量与函数。"""
from __future__ import annotations

from typing import List

ATTENTION_MODULES = [
    ("se", "SE-Net", "轻量通道注意力，额外开销较低。"),
    ("cbam", "CBAM", "结合通道与空间注意力，精度表现均衡。"),
    ("ca", "CoordAttn", "坐标注意力，保留位置信息。"),
    ("eca", "ECA-Net", "高效通道注意力，不依赖全连接层。"),
    ("simam", "SimAM", "基于能量最小化的无参数注意力。"),
    ("ema", "EMA", "指数滑动平均注意力，训练更稳定。"),
    ("gam", "GAM", "全局注意力模块，增强通道与空间建模。"),
    ("bam", "BAM", "轻量瓶颈注意力，适用于分类与检测。"),
    ("triplet", "Triplet Attn", "三分支注意力，增强跨维度交互。"),
    ("nam", "NAM", "基于归一化的注意力，可抑制噪声特征。"),
    ("shuffle", "Shuffle Attn", "带通道重排的高效注意力。"),
    ("psa", "PSA", "极化自注意力，提升长程依赖建模。"),
    ("sknet", "SK-Net", "选择性卷积核注意力，自适应感受野。"),
    ("fcanet", "FcaNet", "基于 DCT 频域描述子的通道注意力。"),
    ("nonlocal", "Non-Local", "全图非局部注意力。"),
    ("crisscross", "CrissCross", "水平与垂直路径的交叉注意力。"),
]

MUTED_LABEL_STYLE = "color:#9CA3AF; font-size:11px;"
SECONDARY_LABEL_STYLE = "color:#6B7280; font-size:11px;"
CHECKBOX_STYLE = "color:#D1D5DB; font-size:11px;"
INPUT_STYLE = (
    "background:#111827; color:#D1D5DB; "
    "font-size:11px; border:1px solid #1F2937;"
)


def parse_layer_expression(value: str) -> List[int]:
    """将形如 ``4,6,8`` 或 ``4-6,9`` 的层表达式解析为整数列表。"""
    if not value:
        return []

    layers: list[int] = []
    for chunk in [part.strip() for part in value.split(",") if part.strip()]:
        if "-" in chunk:
            start_str, end_str = [part.strip() for part in chunk.split("-", 1)]
            start = int(start_str)
            end = int(end_str)
            step = 1 if end >= start else -1
            layers.extend(range(start, end + step, step))
        else:
            layers.append(int(chunk))

    seen = set()
    ordered = []
    for layer in layers:
        if layer not in seen:
            ordered.append(layer)
            seen.add(layer)
    return ordered


__all__ = [
    "ATTENTION_MODULES",
    "CHECKBOX_STYLE",
    "INPUT_STYLE",
    "MUTED_LABEL_STYLE",
    "SECONDARY_LABEL_STYLE",
    "parse_layer_expression",
]
