#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制检查点辅助工具

功能：
- 确保注意力机制参数在保存检查点时被正确包含
- 在加载检查点时恢复注意力机制配置
"""

from __future__ import annotations

from typing import Optional, Dict, Any
import logging
import torch.nn as nn


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def ensure_attention_in_state_dict(
    model: Any, state_dict: Dict[str, Any], logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    确保注意力机制参数被包含在state_dict中

    由于注意力模块是通过setattr挂载到backbone层上的，它们应该自动包含在state_dict中。
    此函数用于验证和确保这一点。

    Args:
        model: YOLO模型实例
        state_dict: 模型的state_dict
        logger: 日志记录器

    Returns:
        更新后的state_dict
    """
    logger = _ensure_logger(logger)

    try:
        # 获取backbone层
        nn_model = getattr(model, "model", None)
        if nn_model is None:
            return state_dict

        layers = getattr(nn_model, "model", None)
        if not isinstance(layers, (list, nn.ModuleList)):
            return state_dict

        # 检查每个层是否有注意力模块
        attention_count = 0
        for idx, layer in enumerate(layers):
            # 检查常见的注意力模块属性名
            for attr_name in dir(layer):
                if (
                    attr_name.endswith("_attention")
                    or attr_name == "combined_attention"
                ):
                    att_module = getattr(layer, attr_name, None)
                    if isinstance(att_module, nn.Module):
                        # 构建预期的state_dict键
                        expected_key = f"model.model.{idx}.{attr_name}"
                        # 检查是否在state_dict中
                        found = False
                        for key in state_dict.keys():
                            if expected_key in key:
                                found = True
                                break

                        if not found:
                            # 尝试从模块获取state_dict
                            try:
                                att_state = att_module.state_dict()
                                for param_name, param_value in att_state.items():
                                    full_key = (
                                        f"model.model.{idx}.{attr_name}.{param_name}"
                                    )
                                    state_dict[full_key] = param_value
                                attention_count += 1
                                logger.debug(
                                    f"添加注意力模块参数到state_dict: {expected_key}"
                                )
                            except Exception as e:
                                logger.warning(
                                    f"无法获取注意力模块 {expected_key} 的state_dict: {e}"
                                )

        if attention_count > 0:
            logger.info(
                f"已确保 {attention_count} 个注意力模块的参数包含在state_dict中"
            )

    except Exception as e:
        logger.warning(f"确保注意力参数包含在state_dict时出错: {e}")

    return state_dict


def load_attention_from_checkpoint(
    model: Any,
    checkpoint_path: str,
    attention_config: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """
    从检查点加载注意力机制参数

    Args:
        model: YOLO模型实例
        checkpoint_path: 检查点文件路径
        attention_config: 注意力配置（如果提供，会先应用配置再加载权重）
        logger: 日志记录器

    Returns:
        是否成功加载
    """
    logger = _ensure_logger(logger)

    try:
        from yolov8.utils.security import safe_torch_load

        # 如果提供了配置，先应用注意力机制
        if attention_config:
            from yolov8.attention_modules.manager import apply_attention_from_config

            # 创建临时配置对象
            class TempConfig:
                def __init__(self, att_cfg):
                    self._att_cfg = att_cfg

                def get(self, key, default=None):
                    if key == "model.attention":
                        return self._att_cfg
                    return default

            temp_config = TempConfig(attention_config)
            apply_attention_from_config(model, temp_config, logger)

        # 加载检查点
        checkpoint = safe_torch_load(
            checkpoint_path, map_location="cpu", weights_only=False
        )

        # 获取模型state_dict
        if isinstance(checkpoint, dict):
            if "model" in checkpoint:
                state_dict = (
                    checkpoint["model"].state_dict()
                    if hasattr(checkpoint["model"], "state_dict")
                    else checkpoint.get("state_dict", checkpoint["model"])
                )
            else:
                state_dict = checkpoint.get("state_dict", checkpoint)
        else:
            state_dict = (
                checkpoint.state_dict()
                if hasattr(checkpoint, "state_dict")
                else checkpoint
            )

        # 加载权重
        nn_model = getattr(model, "model", None)
        if nn_model:
            # 过滤掉不匹配的键（可能由于模型结构变化）
            model_state = nn_model.state_dict()
            filtered_state = {}
            for key, value in state_dict.items():
                if key in model_state and model_state[key].shape == value.shape:
                    filtered_state[key] = value
                elif "attention" in key.lower():
                    # 尝试匹配注意力模块
                    filtered_state[key] = value

            nn_model.load_state_dict(filtered_state, strict=False)
            logger.info("已从检查点加载模型权重（包括注意力机制参数）")
            return True

    except Exception as e:
        logger.error(f"从检查点加载注意力机制参数失败: {e}")
        return False

    return False


def save_attention_checkpoint(
    model: Any,
    checkpoint_path: str,
    additional_info: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """
    保存包含注意力机制参数的检查点

    Args:
        model: YOLO模型实例
        checkpoint_path: 保存路径
        additional_info: 额外信息（如训练epoch、loss等）
        logger: 日志记录器

    Returns:
        是否成功保存
    """
    logger = _ensure_logger(logger)

    try:
        import torch
        from pathlib import Path

        # 获取模型state_dict
        nn_model = getattr(model, "model", None)
        if not nn_model:
            logger.error("无法获取模型，保存失败")
            return False

        state_dict = nn_model.state_dict()

        # 确保注意力参数被包含
        state_dict = ensure_attention_in_state_dict(model, state_dict, logger)

        # 构建检查点字典
        checkpoint = {
            "model": state_dict,
            "attention_config": getattr(model, "_attention_config", None),
        }

        # 添加额外信息
        if additional_info:
            checkpoint.update(additional_info)

        # 保存
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"已保存检查点到: {checkpoint_path}")
        return True

    except Exception as e:
        logger.error(f"保存检查点失败: {e}")
        return False


__all__ = [
    "ensure_attention_in_state_dict",
    "load_attention_from_checkpoint",
    "save_attention_checkpoint",
]
