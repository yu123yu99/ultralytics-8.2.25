#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制管理器

功能：
- 从配置或命令行中读取需要启用的注意力机制（如 se, cbam, ca, eca, simam, ema, gam, bam, triplet, nam, shuffle）；
- 动态导入对应的模块（attention_se.py / attention_cbam.py / attention_ca.py 等）；
- 调用各模块暴露的 `register_attention(model, logger=None)` 函数，在不修改
  YOLO 核心源码的前提下，为模型挂载注意力模块。

约定：
- 所有注意力模块文件命名为 `attention_{name}.py`，并实现：

    def register_attention(model, logger=None): ...

- `model.attention` 配置可以是：
  - 字符串：例如 "se,cbam"
  - 列表：例如 ["se", "cbam"]
  - 未配置/为空：视为不启用注意力机制
"""

from __future__ import annotations

import logging
import importlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch

from yolov8.attention_modules.attention_utils import track_attention_hook


def _discover_attention_modules() -> Dict[str, str]:
    """动态扫描目录下的 attention_*.py 模块"""
    modules = {}
    current_dir = Path(__file__).parent
    # 查找所有以 attention_ 开头的 .py 文件
    for file_path in current_dir.glob("attention_*.py"):
        module_name = file_path.stem
        # 提取 name: attention_{name}.py -> {name}
        if module_name.startswith("attention_"):
            name = module_name.replace("attention_", "")
            if name and name not in ["combiner", "analyzer", "visualizer", "utils"]:
                modules[name] = module_name
    return modules


# 初始化可用模块列表（改为动态获取）
_AVAILABLE_MODULES = _discover_attention_modules()


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def _normalize_attention_list(value: Any) -> List[str]:
    """
    将配置值统一转换为小写字符串列表。
    支持：
    - "se,cbam"
    - ["se", "cbam"]
    - None / 其他：返回空列表
    """
    if value is None:
        return []

    if isinstance(value, str):
        items = [x.strip().lower() for x in value.split(",") if x.strip()]
    elif isinstance(value, Iterable):
        items = [str(x).strip().lower() for x in value if str(x).strip()]
    else:
        return []

    # 过滤“无”等等同于禁用的配置
    disable_tokens = {"none", "无", "off", "disable", "disabled"}
    items = [x for x in items if x not in disable_tokens]

    # 去重保持顺序
    seen = set()
    result: List[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


def _get_backbone_layers(yolo_model: Any) -> Optional[List[Any]]:
    """从 YOLO 模型中获取 backbone 层列表"""
    import torch.nn as nn

    nn_model = getattr(yolo_model, "model", None)
    if nn_model is None:
        return None
    layers = getattr(nn_model, "model", None)
    if isinstance(layers, (list, nn.ModuleList)):
        return list(layers)
    return None


def _infer_out_channels(module: Any) -> Optional[int]:
    """从模块中推断输出通道数"""
    import torch.nn as nn

    cv2 = getattr(module, "cv2", None)
    conv = getattr(cv2, "conv", None) if cv2 is not None else None
    if isinstance(conv, nn.Conv2d):
        return conv.out_channels

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            return sub.out_channels
    return None


def _register_combined_attention(
    model: Any,
    attention_list: List[str],
    combination_type: str,
    fusion: str,
    layer_indices: List[int],
    logger: logging.Logger,
) -> None:
    """注册组合注意力机制"""
    from yolov8.attention_modules.attention_combiner import create_combined_attention

    layers = _get_backbone_layers(model)
    if layers is None:
        logger.debug("组合注意力：未能从模型中解析 backbone 层，已跳过")
        return

    # 使用传入的自定义层位置
    candidate_indices = layer_indices

    for idx in candidate_indices:
        if idx >= len(layers):
            continue

        block = layers[idx]
        channels = _infer_out_channels(block)
        if not channels:
            continue

        if hasattr(block, "combined_attention"):
            continue

        # 创建组合注意力模块
        combined_att = create_combined_attention(
            channels=channels,
            attention_list=attention_list,
            combination_type=combination_type,
            fusion=fusion,
            logger=logger,
        )

        if combined_att is None:
            continue

        block.combined_attention = combined_att

        def _hook_fn(m, inputs, output, att=combined_att):
            if isinstance(output, torch.Tensor):
                return att(output)
            return output

        handle = block.register_forward_hook(_hook_fn)
        track_attention_hook(
            model,
            handle,
            layer_index=idx,
            attribute_name="combined_attention",
        )

        logger.debug(
            f"组合注意力：已在 backbone 层索引 {idx} 挂载（类型: {combination_type}, channels={channels}）"
        )

    logger.info(f"组合注意力机制已注册（类型: {combination_type}）")


def _parse_layer_indices(
    layer_cfg: Any, default_indices: List[int], logger: logging.Logger
) -> List[int]:
    """解析层索引配置"""
    if layer_cfg is None:
        return default_indices

    if isinstance(layer_cfg, (int, str)):
        try:
            return [int(layer_cfg)]
        except ValueError:
            logger.warning(f"无效的层索引配置: {layer_cfg}，使用默认值")
            return default_indices

    if isinstance(layer_cfg, (list, tuple)):
        try:
            indices = [int(x) for x in layer_cfg]
            return sorted(set(indices))  # 去重并排序
        except (ValueError, TypeError):
            logger.warning(f"无效的层索引配置: {layer_cfg}，使用默认值")
            return default_indices

    # 字符串格式，如 "2,4,6" 或 "2-6"
    if isinstance(layer_cfg, str):
        # 支持范围格式，如 "2-6" 表示 [2,3,4,5,6]
        if "-" in layer_cfg:
            try:
                start, end = map(int, layer_cfg.split("-"))
                return list(range(start, end + 1))
            except ValueError:
                pass

        # 支持逗号分隔格式，如 "2,4,6"
        try:
            indices = [int(x.strip()) for x in layer_cfg.split(",") if x.strip()]
            return sorted(set(indices))
        except ValueError:
            pass

    logger.warning(f"无法解析层索引配置: {layer_cfg}，使用默认值")
    return default_indices


def validate_attention_config(
    attention_cfg: Any, logger: Optional[logging.Logger] = None
) -> tuple[bool, Optional[str]]:
    """
    验证注意力配置的有效性

    Returns:
        (is_valid, error_message)
    """
    logger = _ensure_logger(logger)

    if not attention_cfg:
        return True, None

    # 组合模式验证
    if isinstance(attention_cfg, dict) and "combination_type" in attention_cfg:
        modules = attention_cfg.get("modules", [])
        if isinstance(modules, str):
            modules = [x.strip() for x in modules.split(",")]

        if not modules:
            return False, "组合模式需要至少指定一个注意力模块"

        combination_type = attention_cfg.get("combination_type", "").lower()
        if combination_type == "nested" and len(modules) != 2:
            return False, f"嵌套模式需要恰好2个注意力模块，当前有{len(modules)}个"

        if combination_type not in ["serial", "parallel", "nested"]:
            return (
                False,
                f"未知的组合类型: {combination_type}，支持: serial, parallel, nested",
            )

        # 验证模块名称
        for module in modules:
            if module.lower() not in _AVAILABLE_MODULES:
                return (
                    False,
                    f"未知的注意力模块: {module}，可用模块: {', '.join(_AVAILABLE_MODULES.keys())}",
                )

    # 单独模式验证
    elif isinstance(attention_cfg, list):
        for item in attention_cfg:
            if isinstance(item, dict):
                name = item.get("name", "")
                if name and name.lower() not in _AVAILABLE_MODULES:
                    return False, f"未知的注意力模块: {name}"
            elif isinstance(item, str):
                if item.lower() not in _AVAILABLE_MODULES:
                    return False, f"未知的注意力模块: {item}"

    elif isinstance(attention_cfg, str):
        modules = _normalize_attention_list(attention_cfg)
        for module in modules:
            if module.lower() not in _AVAILABLE_MODULES:
                return False, f"未知的注意力模块: {module}"

    return True, None


def apply_attention_from_config(
    model: Any,
    config: Any,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    根据配置中的 `model.attention` 字段，为模型挂载注意力机制。

    支持两种模式：
    1. 单独模式：直接使用各个注意力机制
    2. 组合模式：使用串行、并行或嵌套方式组合多个注意力机制

    配置示例：
    # 单独模式（简单列表）
    model:
      attention:
        - se
        - cbam

    # 单独模式（带位置配置）
    model:
      attention:
        - name: se
          layers: [2, 4, 6]  # 自定义位置
        - name: cbam
          layers: [6, 8, 10]

    # 组合模式
    model:
      attention:
        modules: [se, cbam, ca]
        combination_type: serial
        layers: [4, 6, 8]  # 自定义位置
        fusion: add
    """
    logger = _ensure_logger(logger)

    try:
        attention_cfg = config.get("model.attention", default=[])
    except Exception:
        attention_cfg = []

    # 验证配置
    is_valid, error_msg = validate_attention_config(attention_cfg, logger)
    if not is_valid:
        logger.error(f"注意力配置验证失败: {error_msg}")
        logger.warning("跳过注意力机制挂载")
        return

    # 检查是否为组合模式配置（字典格式，且有combination_type）
    if isinstance(attention_cfg, dict) and "combination_type" in attention_cfg:
        # 组合模式
        attention_list = attention_cfg.get("modules", [])
        if isinstance(attention_list, str):
            attention_list = [x.strip() for x in attention_list.split(",")]

        combination_type = attention_cfg.get("combination_type", "serial").lower()
        fusion = attention_cfg.get("fusion", "add").lower()

        # 解析自定义层位置
        default_layers = {
            "serial": [4, 6, 8],
            "parallel": [5, 7, 9],
            "nested": [6, 8, 10],
        }
        layer_indices = _parse_layer_indices(
            attention_cfg.get("layers"),
            default_layers.get(combination_type, [5, 7, 9]),
            logger,
        )

        attention_list = _normalize_attention_list(attention_list)

        if not attention_list:
            logger.debug("未配置注意力机制模块，跳过注意力挂载")
            return

        if combination_type not in ["serial", "parallel", "nested"]:
            logger.warning(f"未知的组合类型: {combination_type}，使用串行堆叠")
            combination_type = "serial"

        logger.info(
            f"使用组合模式: {combination_type}, 模块: {', '.join(attention_list)}, 层位置: {layer_indices}"
        )
        _register_combined_attention(
            model, attention_list, combination_type, fusion, layer_indices, logger
        )
        return

    # 单独模式
    attention_list = []
    layer_configs = []

    if isinstance(attention_cfg, list):
        for item in attention_cfg:
            if isinstance(item, dict):
                # 字典格式：{name: "se", layers: [2, 4, 6]}
                name = item.get("name", "")
                layers = item.get("layers")
                if name:
                    attention_list.append(name)
                    layer_configs.append(layers)
                else:
                    logger.warning(f"注意力配置项缺少name字段: {item}")
            elif isinstance(item, str):
                # 简单字符串格式
                attention_list.append(item)
                layer_configs.append(None)  # 使用默认位置
            else:
                logger.warning(f"无法解析注意力配置项: {item}")
    else:
        # 字符串格式，如 "se,cbam"
        attention_list = _normalize_attention_list(attention_cfg)
        layer_configs = [None] * len(attention_list)

    if not attention_list:
        logger.debug("未配置注意力机制（model.attention），跳过注意力挂载")
        return

    logger.info(f"准备启用注意力机制: {', '.join(attention_list)}")

    # 默认层位置映射（各注意力机制的默认位置）
    default_layer_map = {
        "se": [2, 4, 6],
        "cbam": [6, 8, 10],
        "ca": [8, 10, 12],
        "eca": [3, 5, 7],
        "simam": [4, 6, 8],
        "ema": [5, 7, 9],
        "gam": [6, 8, 10],
        "bam": [4, 6, 8],
        "triplet": [5, 7, 9],
        "nam": [3, 5, 7],
        "shuffle": [4, 6, 8],
        "psa": [6, 8, 10],
        "sknet": [5, 7, 9],
        "fcanet": [6, 8, 10],
        "nonlocal": [7, 9, 11],
        "crisscross": [7, 9, 11],
    }

    for i, name in enumerate(attention_list):
        module_name = _AVAILABLE_MODULES.get(name)
        if not module_name:
            logger.warning(
                f"未知的注意力机制: {name}（可选: {', '.join(_AVAILABLE_MODULES.keys())}）"
            )
            continue

        # 解析层位置
        layer_cfg = layer_configs[i]
        default_layers = default_layer_map.get(name.lower(), [5, 7, 9])
        layer_indices = _parse_layer_indices(layer_cfg, default_layers, logger)

        try:
            mod = importlib.import_module(f"yolov8.attention_modules.{module_name}")
        except ImportError as e:
            logger.warning(f"导入注意力模块失败: {module_name} ({e})")
            continue

        if not hasattr(mod, "register_attention"):
            logger.warning(
                f"模块 {module_name} 中未找到 register_attention 函数，已跳过"
            )
            continue

        try:
            # 检查是否支持layer_indices参数
            import inspect

            sig = inspect.signature(mod.register_attention)
            if "layer_indices" in sig.parameters:
                mod.register_attention(
                    model, layer_indices=layer_indices, logger=logger
                )
            else:
                # 旧版本不支持自定义位置，使用默认方式
                mod.register_attention(model, logger=logger)
                if layer_indices != default_layers:
                    logger.warning(
                        f"{name} 模块不支持自定义层位置，使用默认位置: {default_layers}"
                    )

            logger.info(f"✓ 已为模型注册注意力机制: {name} (层位置: {layer_indices})")
        except Exception as e:
            logger.warning(f"为模型注册注意力机制 {name} 失败: {e}")
