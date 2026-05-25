#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制可视化工具

功能：
- 生成注意力热力图
- 可视化注意力权重分布
- 对比不同注意力机制的效果
"""

from __future__ import annotations

from typing import Optional, Dict, List, Any, Tuple
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def extract_attention_weights(
    model: Any,
    input_tensor: torch.Tensor,
    layer_indices: List[int],
    logger: Optional[logging.Logger] = None
) -> Dict[int, torch.Tensor]:
    """
    提取注意力权重
    
    Args:
        model: YOLO模型实例（可以是YOLO对象或nn.Module）
        input_tensor: 输入张量
        layer_indices: 要提取的层索引
    
    Returns:
        字典，键为层索引，值为注意力权重
    """
    logger = _ensure_logger(logger)
    attention_weights = {}
    
    def hook_fn(layer_idx):
        def _hook(module, input, output):
            # 尝试从输出中提取注意力权重
            if isinstance(output, torch.Tensor):
                # 计算特征图的统计信息作为注意力指示
                attention_map = torch.mean(torch.abs(output), dim=1, keepdim=True)
                # 调整大小以匹配输入
                if len(input) > 0 and isinstance(input[0], torch.Tensor):
                    target_size = (input[0].shape[2], input[0].shape[3])
                else:
                    target_size = (input_tensor.shape[2], input_tensor.shape[3])
                
                attention_map = F.interpolate(
                    attention_map,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
                attention_weights[layer_idx] = attention_map.squeeze(1).cpu().detach()
        return _hook
    
    hooks = []
    try:
        # 获取backbone层（支持YOLO对象和nn.Module）
        nn_model = getattr(model, "model", model)
        if nn_model is None:
            return attention_weights
        
        layers = getattr(nn_model, "model", None)
        if not isinstance(layers, (list, nn.ModuleList)):
            return attention_weights
        
        # 注册hook
        for idx in layer_indices:
            if idx < len(layers):
                # 查找注意力模块
                block = layers[idx]
                # 检查是否有注意力属性
                for attr_name in dir(block):
                    if attr_name.endswith('_attention') or attr_name == 'combined_attention':
                        att_module = getattr(block, attr_name, None)
                        if att_module is not None:
                            hook = att_module.register_forward_hook(hook_fn(idx))
                            hooks.append(hook)
                            break
        
        # 前向传播
        with torch.no_grad():
            if hasattr(model, 'model'):
                # YOLO对象
                _ = model.model(input_tensor)
            else:
                # nn.Module
                _ = model(input_tensor)
        
    finally:
        # 移除hooks
        for hook in hooks:
            hook.remove()
    
    return attention_weights


def visualize_attention_heatmap(
    attention_map: np.ndarray,
    original_image: np.ndarray,
    output_path: Optional[str] = None,
    alpha: float = 0.6
) -> np.ndarray:
    """
    可视化注意力热力图
    
    Args:
        attention_map: 注意力图 (H, W)
        original_image: 原始图像 (H, W, 3)
        output_path: 输出路径
        alpha: 叠加透明度
    
    Returns:
        叠加后的图像
    """
    if not VISUALIZATION_AVAILABLE:
        return original_image
    
    try:
        # 归一化注意力图
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        # 调整大小以匹配图像
        if attention_map.shape != original_image.shape[:2]:
            attention_map = cv2.resize(attention_map, (original_image.shape[1], original_image.shape[0]))
        
        # 转换为热力图
        heatmap = cv2.applyColorMap((attention_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # 叠加
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
        
        # 保存
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        return overlay
    except Exception as e:
        logging.warning(f"可视化注意力热力图失败: {e}")
        return original_image


__all__ = [
    "extract_attention_weights",
    "visualize_attention_heatmap",
]
