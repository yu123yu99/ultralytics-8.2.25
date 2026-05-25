#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量优化器初始化辅助函数
提供统一的批量优化器创建逻辑
"""
from typing import Optional
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


def init_batch_optimizer(config, device: str, logger_instance=None):
    """
    初始化批量优化器
    
    Args:
        config: 配置对象
        device: 设备（'cpu', 'cuda', 'cuda:0'等）
        logger_instance: 日志记录器（可选）
    
    Returns:
        BatchOptimizer实例，如果初始化失败或不启用则返回None
    """
    log = logger_instance or logger
    
    try:
        # 检查是否启用批量优化
        batch_optimization_enabled = config.get("prediction.batch_optimization.enabled", default=False)
        if not batch_optimization_enabled:
            return None
        
        # CPU设备不启用批量优化
        if device == "cpu":
            log.debug("CPU设备不支持批量优化，跳过")
            return None
            
        import torch
        from yolov8.utils.batch_optimizer import BatchOptimizer, BatchConfig
        
        # 创建批量优化配置
        batch_config = BatchConfig(
            initial_batch_size=config.get("prediction.batch_optimization.initial_batch_size", default=8),
            min_batch_size=config.get("prediction.batch_optimization.min_batch_size", default=1),
            max_batch_size=config.get("prediction.batch_optimization.max_batch_size", default=32),
            auto_adjust=config.get("prediction.batch_optimization.auto_adjust", default=True),
        )
        
        # 标准化设备名称
        torch_device = torch.device(
            device if isinstance(device, str) else f"cuda:{device}" if isinstance(device, int) else "cuda"
        )
        
        # 创建批量优化器
        batch_optimizer = BatchOptimizer(device=torch_device, config=batch_config)
        log.info(f"✓ 批量优化器已启用，初始批量大小: {batch_config.initial_batch_size}")
        
        return batch_optimizer
        
    except (ImportError, Exception) as e:
        log.warning(f"批量优化器初始化失败 (将回退到默认模式): {e}")
        return None
