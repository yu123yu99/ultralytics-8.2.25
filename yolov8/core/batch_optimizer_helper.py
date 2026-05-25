#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量优化器辅助模块 (shim)
提供统一的批量优化器创建逻辑，支持 mock.patch 替换 BatchOptimizer/BatchConfig。
由架构师智能体维护 (2026-02-22)
"""

from typing import Optional

# ── 顶层导入：让 patch('yolov8.core.batch_optimizer_helper.BatchOptimizer') 生效 ──
try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from yolov8.utils.batch_optimizer import BatchOptimizer, BatchConfig  # type: ignore
except ImportError:
    BatchOptimizer = None  # type: ignore[assignment]
    BatchConfig = None  # type: ignore[assignment]

try:
    from yolov8.utils.common.standardized_logger import get_logger
    _logger = get_logger(__name__)
except Exception:
    import logging
    _logger = logging.getLogger(__name__)


def init_batch_optimizer(config, device, logger_instance=None):
    """
    初始化批量优化器

    Args:
        config: 配置对象（需实现 get(key, default=...) 接口）
        device: 设备字符串（'cpu', 'cuda', 'cuda:0'等）或整数
        logger_instance: 日志记录器（可选，None 则使用模块级 logger）

    Returns:
        BatchOptimizer 实例；未启用/初始化失败时返回 None
    """
    log = logger_instance or _logger

    try:
        # 检查是否启用批量优化
        batch_optimization_enabled = config.get(
            "prediction.batch_optimization.enabled", default=False
        )
        if not batch_optimization_enabled:
            return None

        # CPU 设备不启用批量优化
        device_str = str(device) if not isinstance(device, str) else device
        if device_str == "cpu":
            log.debug("CPU 设备不支持批量优化，跳过")
            return None

        # 检查依赖是否可用（使用模块级别变量，以便 patch 生效）
        if torch is None or BatchOptimizer is None or BatchConfig is None:
            log.warning("批量优化器依赖不可用（torch/BatchOptimizer/BatchConfig），将回退到默认模式")
            return None

        # 创建批量优化配置
        batch_config = BatchConfig(
            initial_batch_size=config.get(
                "prediction.batch_optimization.initial_batch_size", default=8
            ),
            min_batch_size=config.get(
                "prediction.batch_optimization.min_batch_size", default=1
            ),
            max_batch_size=config.get(
                "prediction.batch_optimization.max_batch_size", default=32
            ),
            auto_adjust=config.get(
                "prediction.batch_optimization.auto_adjust", default=True
            ),
        )

        # 标准化设备名称
        torch_device = torch.device(
            device if isinstance(device, str) else f"cuda:{device}"
        )

        # 创建批量优化器
        batch_optimizer = BatchOptimizer(device=torch_device, config=batch_config)
        log.info(
            f"✓ 批量优化器已启用，初始批量大小: {batch_config.initial_batch_size}"
        )
        return batch_optimizer

    except Exception as e:
        log.warning(f"批量优化器初始化失败 (将回退到默认模式): {e}")
        return None


__all__ = ["init_batch_optimizer", "BatchOptimizer", "BatchConfig", "torch"]
