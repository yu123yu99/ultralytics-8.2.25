#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制通用工具函数
"""

from __future__ import annotations

from typing import Optional, Any, List
import logging

import torch
import torch.nn as nn


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def _infer_out_channels(module: nn.Module) -> Optional[int]:
    """从模块中推断输出通道数"""
    cv2 = getattr(module, "cv2", None)
    conv = getattr(cv2, "conv", None) if cv2 is not None else None
    if isinstance(conv, nn.Conv2d):
        return conv.out_channels

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            return sub.out_channels
    return None


def _get_backbone_layers(yolo_model: Any) -> Optional[List[nn.Module]]:
    """从 YOLO 模型中获取 backbone 层列表"""
    nn_model = getattr(yolo_model, "model", None)
    if nn_model is None:
        return None
    layers = getattr(nn_model, "model", None)
    if isinstance(layers, (list, nn.ModuleList)):
        return list(layers)
    return None


def register_attention_to_layers(
    model: Any,
    attention_block_class: type,
    attention_name: str,
    default_indices: List[int],
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    通用的注意力机制注册函数
    
    Args:
        model: YOLO 模型实例
        attention_block_class: 注意力块类（如 SEBlock, CBAMBlock 等）
        attention_name: 注意力机制名称（用于日志和属性名）
        default_indices: 默认层索引列表
        layer_indices: 自定义层索引列表，如果为None则使用default_indices
        logger: 日志记录器
    """
    logger = _ensure_logger(logger)
    
    layers = _get_backbone_layers(model)
    if layers is None:
        logger.debug(f"{attention_name} 注意力：未能从模型中解析 backbone 层，已跳过")
        return

    # 使用自定义层索引或默认值
    candidate_indices = layer_indices if layer_indices is not None else default_indices

    # 用于保存 hook，避免被垃圾回收
    if not hasattr(model, "_attention_hooks"):
        model._attention_hooks = []  # type: ignore[attr-defined]

    for idx in candidate_indices:
        if idx >= len(layers):
            logger.debug(f"{attention_name} 注意力：层索引 {idx} 超出范围（总层数: {len(layers)}），已跳过")
            continue

        block = layers[idx]
        channels = _infer_out_channels(block)
        if not channels:
            logger.debug(f"{attention_name} 注意力：无法推断层索引 {idx} 的通道数，已跳过")
            continue

        # 避免重复注册
        attr_name = f"{attention_name.lower()}_attention"
        if hasattr(block, attr_name):
            logger.debug(f"{attention_name} 注意力：层索引 {idx} 已存在，已跳过")
            continue

        # 创建注意力模块
        try:
            attention_block = attention_block_class(channels)
        except Exception as e:
            logger.warning(f"{attention_name} 注意力：创建模块失败（层 {idx}）: {e}")
            continue

        # 将注意力模块挂到原 block 上
        setattr(block, attr_name, attention_block)

        def _hook_fn(m: nn.Module, inputs, output, att=attention_block):
            if isinstance(output, torch.Tensor):
                return att(output)
            return output

        handle = block.register_forward_hook(_hook_fn)
        model._attention_hooks.append(handle)  # type: ignore[attr-defined]

        logger.debug(f"{attention_name} 注意力：已在 backbone 层索引 {idx} 挂载（channels={channels}）")

    used_indices = [idx for idx in candidate_indices if idx < len(layers)]
    if used_indices:
        logger.info(f"{attention_name} 注意力机制已注册（层位置: {used_indices}）")
    else:
        logger.warning(f"{attention_name} 注意力机制：没有有效的层位置，未注册任何模块")


__all__ = [
    "_ensure_logger",
    "_infer_out_channels",
    "_get_backbone_layers",
    "register_attention_to_layers",
]
