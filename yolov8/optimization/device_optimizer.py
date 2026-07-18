"""
设备优化模块
负责根据设备类型推荐最佳模型和配置
"""

import logging
from typing import Any, Optional

from .base import BaseOptimizer


class DeviceOptimizer(BaseOptimizer):
    """
    设备优化器
    根据设备类型推荐最佳模型和优化策略
    """

    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None,
        model_instance: Optional[Any] = None,
    ):
        """初始化设备优化器"""
        super().__init__(model_path, logger, config_manager)
        self.model = model_instance

        # 初始化设备检测器
        try:
            from yolov8.utils.device import DeviceDetector

            self.device_detector = DeviceDetector(logger)
        except ImportError:
            self.device_detector = None
            self.logger.warning("设备检测模块不可用")

    def optimize(self, target_device: Optional[str] = None, **kwargs) -> str:
        """
        执行设备优化

        Args:
            target_device: 目标设备类型
            **kwargs: 其他参数

        Returns:
            优化后的模型路径
        """
        return self.optimize_for_device(target_device=target_device, **kwargs)

    def get_recommended_model(self, auto_detect: bool = True) -> str:
        """
        根据检测到的设备类型自动推荐最佳模型

        Args:
            auto_detect: 是否自动检测设备

        Returns:
            推荐的模型名称
        """
        # 获取设备优化配置
        try:
            from yolov8.utils.device import get_optimized_config_for_device

            config = get_optimized_config_for_device(
                device_type=None, logger=self.logger
            )
        except Exception as e:
            self.logger.warning(
                f"获取设备配置失败: {e},使用默认模型 yolov8/weights/yolov8n.pt"
            )
            return "yolov8/weights/yolov8n.pt"

        # 提取推荐的模型大小
        model_size = config.get("recommended_model_size", "n")

        # 构建推荐的模型名称
        recommended_model = f"yolov8/weights/yolov8{model_size}.pt"

        self.logger.info(f"根据设备检测结果,推荐使用模型: {recommended_model}")
        self.logger.info(
            f"推荐配置: 图像尺寸={config.get('recommended_imgsz')}, 批次大小={config.get('recommended_batch_size')}"
        )

        return recommended_model

    def optimize_for_device(
        self, target_device: Optional[str] = None, auto_detect: bool = True
    ) -> str:
        """
        根据目标设备优化模型

        Args:
            target_device: 目标设备类型
            auto_detect: 是否自动检测设备

        Returns:
            优化后的模型路径
        """
        normalized_target = (
            target_device.strip().lower()
            if isinstance(target_device, str)
            else target_device
        )

        # None 和显式的 auto 都表示由设备检测器选择策略。
        if normalized_target in (None, "auto") and auto_detect:
            if self.device_detector:
                target_device = self.device_detector.detect()
            else:
                self.logger.warning("无法自动检测设备,使用默认优化策略")
                target_device = "cpu"
        elif normalized_target in (None, "auto"):
            target_device = "cpu"
        else:
            target_device = normalized_target

        self.logger.info(f"为设备类型 '{target_device}' 优化模型...")

        # 根据设备类型选择最佳导出格式
        optimized_path = self.model_path

        try:
            if target_device == "jetson":
                # Jetson设备使用TensorRT
                exporter = self._create_exporter()
                optimized_path = exporter.export_tensorrt(fp16=True)

            elif target_device == "raspberry":
                # 树莓派使用TFLite或ONNX
                exporter = self._create_exporter()
                optimized_path = exporter.export_onnx(dynamic=False, half=False)

            elif target_device == "x86":
                # x86边缘设备使用OpenVINO
                exporter = self._create_exporter()
                optimized_path = exporter.export_openvino()

            elif target_device == "gpu":
                # GPU使用TensorRT或ONNX
                exporter = self._create_exporter()
                optimized_path = exporter.export_tensorrt(fp16=True)

            else:  # cpu
                # CPU使用ONNX
                exporter = self._create_exporter()
                optimized_path = exporter.export_onnx()

            self.logger.info(f"设备优化完成: {optimized_path}")
            return optimized_path

        except Exception as exc:
            self.logger.error(f"设备优化失败: {exc}", exc_info=True)
            raise RuntimeError(f"设备优化失败: {exc}") from exc

    def _create_exporter(self):
        """Create an exporter that reuses the model loaded by the facade."""
        from .exporter import ModelExporter

        return ModelExporter(
            self.model_path,
            self.logger,
            self.config,
            model_instance=self.model,
        )

    def get_device_recommendations(self) -> dict:
        """
        获取设备优化建议

        Returns:
            优化建议字典
        """
        if not self.device_detector:
            return {}

        device_type = self.device_detector.detect()
        device_info = self.device_detector.get_device_info()

        try:
            from yolov8.utils.device import get_optimized_config_for_device

            config = get_optimized_config_for_device(
                device_type=device_type, logger=self.logger
            )
        except Exception:
            config = {}

        return {
            "device_type": device_type,
            "device_info": device_info,
            "recommended_model": self.get_recommended_model(),
            "recommended_format": self._get_recommended_format(device_type),
            "recommended_config": config,
        }

    def _get_recommended_format(self, device_type: str) -> str:
        """
        获取推荐的导出格式

        Args:
            device_type: 设备类型

        Returns:
            推荐的格式
        """
        format_map = {
            "jetson": "TensorRT",
            "raspberry": "ONNX",
            "x86": "OpenVINO",
            "gpu": "TensorRT",
            "cpu": "ONNX",
        }
        return format_map.get(device_type, "ONNX")
