#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
设备检测模块
提供设备类型检测和硬件信息获取功能

向后兼容性说明:
此模块保持与原device.py的完全兼容性，所有原有的导入方式仍然有效
"""

# 从子模块导入函数
from .cuda_utils import has_cuda, get_gpu_info, get_gpu_count, get_gpu_memory
from .cpu_detector import CPUDetector
from .gpu_detector import GPUDetector
from .hardware_info import get_cpu_info, get_memory_info, get_storage_info
from .jetson_detector import JetsonDetector
from .raspberry_detector import RaspberryDetector

# 导入主设备检测器（从 detector.py 子模块导入，避免循环导入）
from .detector import DeviceDetector, detect_device, get_optimized_config_for_device


# detect_device 没有 get_device_performance_tips 等——为后向兼容提供占位符
def get_device_performance_tips(device_type: str = None) -> str:
    """返回设备性能优化建议（向后兼容占位符）"""
    tips = {
        "jetson": "Jetson设备建议使用TensorRT加速推理",
        "raspberry": "树莓派建议使用ONNX Runtime",
        "gpu": "GPU设备建议使用CUDA半精度推理",
        "cpu": "CPU设备建议减小batch_size和输入尺寸",
        "x86": "x86边缘设备建议使用OpenVINO",
    }
    return tips.get(device_type or "cpu", tips["cpu"])


# 导出所有公共接口


class DeviceManager:
    """Small compatibility entrypoint for legacy get_device/get_gpu_ids callers."""

    def __init__(self, cfg=None):
        self.cfg = cfg

    def get_device(self) -> str:
        if self.cfg is None:
            return "cpu"
        device = self.cfg.get("inference.device", "auto")
        if device == "auto" or device is None:
            return DeviceDetector().detect()
        return device

    def get_gpu_ids(self) -> list:
        if self.cfg is None:
            return [0]
        return self.cfg.get("training.gpu_ids", [0])


def get_device(cfg=None):
    return DeviceManager(cfg).get_device()


def get_gpu_ids(cfg=None):
    return DeviceManager(cfg).get_gpu_ids()


__all__ = [
    # CUDA工具
    "has_cuda",
    "get_gpu_info",
    "get_gpu_count",
    "get_gpu_memory",
    # 硬件信息
    "get_cpu_info",
    "get_memory_info",
    "get_storage_info",
    # 设备检测器（保持向后兼容）
    "DeviceDetector",
    "DeviceManager",
    "CPUDetector",
    "GPUDetector",
    "JetsonDetector",
    "RaspberryDetector",
    "detect_device",
    "get_device",
    "get_device_performance_tips",
    "get_gpu_ids",
    "get_optimized_config_for_device",
]
