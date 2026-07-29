#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨设备训练恢复模块
支持在不同设备间恢复训练，自动适配设备差异
"""

import logging
from typing import Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.device_resolution import torch_cuda_is_usable


@dataclass
class DeviceInfo:
    """设备信息"""

    device_type: str  # 'cuda', 'cpu', 'mps'
    device_id: Optional[int] = None
    device_name: Optional[str] = None
    memory_gb: Optional[float] = None


class CrossDeviceResume:
    """
    跨设备训练恢复
    支持在不同设备间恢复训练
    """

    def __init__(self, logger=None):
        """
        初始化跨设备恢复

        Args:
            logger: 日志记录器（可选，默认使用 StandardizedLogger）
        """
        self.logger = logger or get_logger(__name__)

        # 统计信息
        self._total_resumes = 0
        self._cross_device_resumes = 0
        self._device_adaptations = 0

    def detect_current_device(self) -> DeviceInfo:
        """
        检测当前设备

        Returns:
            设备信息
        """
        device_info = DeviceInfo(device_type="cpu")

        try:
            import torch

            if torch_cuda_is_usable(torch):
                try:
                    device_id = int(torch.cuda.current_device())
                    properties = torch.cuda.get_device_properties(device_id)
                    device_info = DeviceInfo(
                        device_type="cuda",
                        device_id=device_id,
                        device_name=torch.cuda.get_device_name(device_id),
                        memory_gb=properties.total_memory / (1024**3),
                    )
                except (AssertionError, RuntimeError) as exc:
                    self.logger.warning("CUDA 设备状态无效，回退到 CPU: %s", exc)
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device_info.device_type = "mps"
                device_info.device_name = "Apple Silicon"
        except ImportError:
            pass

        return device_info

    def extract_checkpoint_device_info(self, checkpoint_path: str) -> Optional[DeviceInfo]:
        """
        从检查点提取设备信息

        Args:
            checkpoint_path: 检查点路径

        Returns:
            设备信息（如果可提取）
        """
        try:
            from yolov8.utils.security import safe_torch_load
            checkpoint = safe_torch_load(checkpoint_path, map_location="cpu", weights_only=False)

            # 从检查点元数据提取设备信息
            device_info = DeviceInfo(device_type="cpu")

            if "device" in checkpoint:
                device_str = checkpoint["device"]
                if "cuda" in device_str:
                    device_info.device_type = "cuda"
                    # 尝试提取设备ID
                    if ":" in device_str:
                        try:
                            device_info.device_id = int(device_str.split(":")[1])
                        except Exception as e:
                            # 设备ID提取失败，使用默认值（不影响主流程）
                            self.logger.debug(f"设备ID提取失败: {e}")

            if "metadata" in checkpoint:
                metadata = checkpoint["metadata"]
                if "device_type" in metadata:
                    device_info.device_type = metadata["device_type"]
                if "device_name" in metadata:
                    device_info.device_name = metadata["device_name"]

            return device_info

        except Exception as e:
            self.logger.warning(f"提取检查点设备信息失败: {e}")
            return None

    def adapt_checkpoint_for_device(
        self, checkpoint_path: str, target_device: DeviceInfo, output_path: Optional[str] = None
    ) -> str:
        """
        适配检查点到目标设备

        Args:
            checkpoint_path: 源检查点路径
            target_device: 目标设备信息
            output_path: 输出路径（None则覆盖原文件）

        Returns:
            适配后的检查点路径
        """
        self._total_resumes += 1

        try:
            import torch

            # 加载检查点
            from yolov8.utils.security import safe_torch_load
            checkpoint = safe_torch_load(checkpoint_path, map_location="cpu", weights_only=False)

            # 提取源设备信息
            source_device = self.extract_checkpoint_device_info(checkpoint_path)

            if source_device and source_device.device_type != target_device.device_type:
                self._cross_device_resumes += 1
                self.logger.info(f"跨设备恢复: {source_device.device_type} -> {target_device.device_type}")

            # 适配模型状态字典
            if "model" in checkpoint or "state_dict" in checkpoint:
                state_dict = checkpoint.get("model", checkpoint.get("state_dict", {}))

                # 移除设备特定的键（如果有）
                adapted_state_dict = {}
                for key, value in state_dict.items():
                    # 如果是Tensor，确保在CPU上
                    if hasattr(value, "cpu"):
                        adapted_state_dict[key] = value.cpu()
                    else:
                        adapted_state_dict[key] = value

                # 更新检查点
                if "model" in checkpoint:
                    checkpoint["model"] = adapted_state_dict
                if "state_dict" in checkpoint:
                    checkpoint["state_dict"] = adapted_state_dict

            # 更新设备信息
            if "metadata" not in checkpoint:
                checkpoint["metadata"] = {}

            checkpoint["metadata"]["original_device"] = source_device.device_type if source_device else "unknown"
            checkpoint["metadata"]["target_device"] = target_device.device_type
            checkpoint["metadata"]["adapted_at"] = str(Path(checkpoint_path).stat().st_mtime)

            # 保存适配后的检查点
            if output_path is None:
                output_path = checkpoint_path

            torch.save(checkpoint, output_path)
            self._device_adaptations += 1

            self.logger.info(f"检查点已适配到设备: {target_device.device_type}")

            return output_path

        except Exception as e:
            self.logger.error(f"适配检查点失败: {e}", exc_info=True)
            raise

    def resume_training(
        self, checkpoint_path: str, model, optimizer: Optional[Any] = None, target_device: Optional[DeviceInfo] = None
    ) -> Dict[str, Any]:
        """
        恢复训练

        Args:
            checkpoint_path: 检查点路径
            model: 模型对象
            optimizer: 优化器（可选）
            target_device: 目标设备（None则自动检测）

        Returns:
            恢复信息字典
        """
        if target_device is None:
            target_device = self.detect_current_device()

        # 适配检查点
        adapted_path = self.adapt_checkpoint_for_device(checkpoint_path, target_device)

        # 加载检查点
        try:
            from yolov8.utils.security import safe_torch_load
            checkpoint = safe_torch_load(adapted_path, map_location="cpu", weights_only=False)

            # 加载模型状态
            if hasattr(model, "load_state_dict"):
                if "model" in checkpoint:
                    model.load_state_dict(checkpoint["model"])
                elif "state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["state_dict"])

            # 加载优化器状态
            if optimizer is not None and "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])

            # 提取训练信息
            resume_info = {
                "epoch": checkpoint.get("epoch", 0),
                "best_metric": checkpoint.get("best_metric", 0.0),
                "device_adapted": self._device_adaptations > 0,
                "source_device": checkpoint.get("metadata", {}).get("original_device", "unknown"),
                "target_device": target_device.device_type,
            }

            self.logger.info(f"训练已恢复: epoch={resume_info['epoch']}")

            return resume_info

        except Exception as e:
            self.logger.error(f"恢复训练失败: {e}", exc_info=True)
            raise

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_resumes": self._total_resumes,
            "cross_device_resumes": self._cross_device_resumes,
            "device_adaptations": self._device_adaptations,
        }


def create_cross_device_resume(logger: Optional[logging.Logger] = None) -> CrossDeviceResume:
    """
    创建跨设备恢复实例

    Args:
        logger: 日志记录器

    Returns:
        CrossDeviceResume实例
    """
    return CrossDeviceResume(logger)
