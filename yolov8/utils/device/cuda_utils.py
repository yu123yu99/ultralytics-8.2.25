#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CUDA和GPU工具模块
提供CUDA检测和GPU信息获取功能
"""
from typing import Optional
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


def has_cuda() -> bool:
    """
    检测是否支持CUDA
    
    Returns:
        是否支持CUDA
    """
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def get_gpu_info(cached_gpu_info: Optional[str] = None) -> Optional[str]:
    """
    获取GPU信息
    
    Args:
        cached_gpu_info: 缓存的GPU信息（可选）
    
    Returns:
        GPU信息字符串，格式: "设备名称 (共N个设备, 显存: XGB)"
    """
    # 如果有缓存，直接返回
    if cached_gpu_info is not None:
        return cached_gpu_info
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            # 获取GPU内存信息
            gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            gpu_memory_total = round(gpu_memory_total, 1)
            gpu_info = f"{device_name} (共{device_count}个设备, 显存: {gpu_memory_total}GB)"
            return gpu_info
    except Exception as e:
        logger.debug(f"获取GPU信息失败，忽略并继续: {e}")
    
    return None


def get_gpu_count() -> int:
    """
    获取可用GPU数量
    
    Returns:
        GPU数量
    """
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass
    return 0


def get_gpu_memory(device_id: int = 0) -> Optional[float]:
    """
    获取指定GPU的总显存（GB）
    
    Args:
        device_id: GPU设备ID
    
    Returns:
        显存大小（GB），如果获取失败则返回None
    """
    try:
        import torch
        if torch.cuda.is_available() and device_id < torch.cuda.device_count():
            gpu_memory_total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
            return round(gpu_memory_total, 1)
    except Exception as e:
        logger.debug(f"获取GPU显存失败: {e}")
    return None
