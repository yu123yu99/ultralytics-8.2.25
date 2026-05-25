#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制移除工具

功能：
- 移除已注册的注意力机制（从模型实例中）
- 清理相关的hooks和模块

重要说明：
1. 这个工具只从当前模型实例中移除注意力机制，不会修改配置文件。
   如果重新加载模型或重新应用配置，注意力机制会再次被注册。

2. PyTorch的forward hook一旦注册就无法直接移除，只能通过以下方式处理：
   - 移除注意力模块属性：删除模块属性后，hook仍然存在但会失效（因为无法访问模块）
   - 清理hook列表：虽然无法真正移除hook，但清理列表可以避免重复引用
   - 最佳实践：移除注意力模块后，建议重新创建模型实例以确保完全清理

3. 如果需要在运行时动态切换注意力机制，建议：
   - 使用条件判断在forward hook中控制是否应用注意力
   - 或者重新加载模型并应用新的配置
"""

from __future__ import annotations

from typing import Optional, List, Any
import logging
import torch.nn as nn


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def remove_attention_from_model(
    model: Any,
    attention_names: Optional[List[str]] = None,
    layer_indices: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None
) -> int:
    """
    从已加载的模型实例中移除注意力机制
    
    注意：这个函数只从当前模型实例中移除注意力机制，不会修改配置文件。
    如果重新加载模型或重新应用配置，注意力机制会再次被注册。
    
    Args:
        model: YOLO模型实例（已加载的模型）
        attention_names: 要移除的注意力机制名称列表，如 ["se", "cbam"]。如果为None，移除所有
        layer_indices: 要移除的层索引列表，如果为None，移除所有层
        logger: 日志记录器
    
    Returns:
        移除的注意力模块数量
    """
    logger = _ensure_logger(logger)
    
    try:
        # 获取backbone层
        nn_model = getattr(model, "model", None)
        if nn_model is None:
            logger.warning("无法获取模型，移除失败")
            return 0
        
        layers = getattr(nn_model, "model", None)
        if not isinstance(layers, (list, nn.ModuleList)):
            logger.warning("无法获取backbone层，移除失败")
            return 0
        
        removed_count = 0
        
        # 获取所有hooks
        hooks = getattr(model, "_attention_hooks", [])
        
        for idx, layer in enumerate(layers):
            # 如果指定了层索引，只处理指定的层
            if layer_indices is not None and idx not in layer_indices:
                continue
            
            # 检查所有可能的注意力模块属性
            attrs_to_remove = []
            for attr_name in dir(layer):
                if attr_name.endswith('_attention') or attr_name == 'combined_attention':
                    # 如果指定了注意力名称，检查是否匹配
                    if attention_names is not None:
                        matched = False
                        for att_name in attention_names:
                            if attr_name.startswith(att_name.lower()):
                                matched = True
                                break
                        if not matched:
                            continue
                    
                    attrs_to_remove.append(attr_name)
            
            # 移除属性
            for attr_name in attrs_to_remove:
                if hasattr(layer, attr_name):
                    delattr(layer, attr_name)
                    removed_count += 1
                    logger.debug(f"已移除层 {idx} 的注意力模块: {attr_name}")
        
        # 移除hooks
        # 注意：PyTorch的forward hook一旦注册就无法直接移除。
        # 我们通过以下方式处理：
        # 1. 移除注意力模块属性后，hook仍然存在但会失效（因为无法访问模块）
        # 2. 清理hook列表可以避免重复引用，但hook对象本身仍会保留在内存中
        # 3. 如果需要完全清理，建议重新创建模型实例
        if hasattr(model, "_attention_hooks"):
            hooks = model._attention_hooks  # type: ignore[attr-defined]
            # 尝试移除hook（虽然PyTorch不支持直接移除，但我们可以尝试）
            for hook in hooks:
                # PyTorch hook 无法直接 remove，清理列表即可避免重复引用
                _ = hook  # noqa: suppress unused warning
            model._attention_hooks.clear()  # type: ignore[attr-defined]
            logger.debug(f"已清理 {len(hooks)} 个注意力hooks列表引用")
            logger.info("注意：PyTorch的forward hook无法直接移除，hook对象仍会保留在内存中。"
                       "如需完全清理，建议重新创建模型实例。")
        
        if removed_count > 0:
            logger.info(f"已移除 {removed_count} 个注意力模块")
        else:
            logger.info("未找到要移除的注意力模块")
        
        return removed_count
        
    except Exception as e:
        logger.error(f"移除注意力机制失败: {e}")
        return 0


def remove_all_attention(model: Any, logger: Optional[logging.Logger] = None) -> int:
    """
    移除模型中的所有注意力机制
    
    Args:
        model: YOLO模型实例
        logger: 日志记录器
    
    Returns:
        移除的注意力模块数量
    """
    return remove_attention_from_model(model, attention_names=None, layer_indices=None, logger=logger)


__all__ = [
    "remove_attention_from_model",
    "remove_all_attention",
]
