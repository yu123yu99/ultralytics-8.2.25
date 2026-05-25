#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型性能预测器
在训练前预估训练时间和资源需求，预测模型大小和推理速度
"""

import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import time

logger = logging.getLogger(__name__)


class ModelPerformancePredictor:
    """
    模型性能预测器
    基于历史数据和模型配置预测性能指标
    """

    def __init__(self, history_file: Optional[str] = None, logger: Optional[logging.Logger] = None):
        """
        初始化性能预测器

        Args:
            history_file: 历史数据文件路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        try:
            from yolov8.utils.path import get_path_helper
            base = get_path_helper().base_dir
        except ImportError:
            base = Path(".")
        self.history_file = Path(history_file) if history_file else base / "runs/performance_history.json"
        self.history_data: List[Dict[str, Any]] = []
        self._load_history()

    def _load_history(self):
        """加载历史数据"""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.history_data = json.load(f)
            except Exception as e:
                self.logger.warning(f"加载历史数据失败: {e}")
                self.history_data = []

    def predict_training_time(
        self, dataset_size: int, epochs: int, batch_size: int, model_size: str = "yolov8n", device: str = "cuda"
    ) -> Dict[str, Any]:
        """
        预测训练时间

        Args:
            dataset_size: 数据集大小（图像数）
            epochs: 训练轮数
            batch_size: 批次大小
            model_size: 模型大小 ('yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x')
            device: 设备类型

        Returns:
            预测结果字典
        """
        # 基于历史数据估算
        # 简化实现：使用经验公式
        base_time_per_epoch = {"yolov8n": 60, "yolov8s": 90, "yolov8m": 150, "yolov8l": 240, "yolov8x": 360}  # 秒

        base_time = base_time_per_epoch.get(model_size, 120)

        # 根据数据集大小和批次大小调整
        iterations_per_epoch = dataset_size / batch_size
        time_per_epoch = base_time * (iterations_per_epoch / 100)  # 假设100次迭代为基准

        # 设备调整
        if device == "cpu":
            time_per_epoch *= 5  # CPU通常慢5倍

        total_time = time_per_epoch * epochs

        # 转换为更友好的格式
        hours = total_time / 3600
        minutes = (total_time % 3600) / 60

        return {
            "total_seconds": total_time,
            "total_hours": hours,
            "total_minutes": minutes,
            "time_per_epoch": time_per_epoch,
            "estimated_completion": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + total_time)),
            "confidence": "medium",  # 预测置信度
        }

    def predict_model_size(self, model_size: str = "yolov8n", input_size: int = 640) -> Dict[str, Any]:
        """
        预测模型大小

        Args:
            model_size: 模型大小
            input_size: 输入图像尺寸

        Returns:
            模型大小预测
        """
        # 经验值（MB）
        base_sizes = {"yolov8n": 6.2, "yolov8s": 21.5, "yolov8m": 49.7, "yolov8l": 83.7, "yolov8x": 136.7}

        base_size = base_sizes.get(model_size, 20.0)

        # 输入尺寸影响（简化）
        size_factor = (input_size / 640) ** 2

        predicted_size = base_size * size_factor

        return {
            "size_mb": predicted_size,
            "size_gb": predicted_size / 1024,
            "base_size": base_size,
            "model_size": model_size,
            "input_size": input_size,
        }

    def predict_inference_speed(
        self, model_size: str = "yolov8n", device: str = "cuda", input_size: int = 640, batch_size: int = 1
    ) -> Dict[str, Any]:
        """
        预测推理速度

        Args:
            model_size: 模型大小
            device: 设备类型
            input_size: 输入图像尺寸
            batch_size: 批次大小

        Returns:
            推理速度预测
        """
        # 基准FPS（单张图像，640x640）
        base_fps = {
            "yolov8n": {"cuda": 200, "cpu": 15},
            "yolov8s": {"cuda": 150, "cpu": 10},
            "yolov8m": {"cuda": 100, "cpu": 6},
            "yolov8l": {"cuda": 70, "cpu": 4},
            "yolov8x": {"cuda": 50, "cpu": 3},
        }

        model_fps = base_fps.get(model_size, {"cuda": 100, "cpu": 10})
        base_fps_value = model_fps.get(device, model_fps["cuda"])

        # 输入尺寸影响
        size_factor = (640 / input_size) ** 2

        # 批次大小影响（批量处理通常更高效）
        batch_factor = 1.0 + (batch_size - 1) * 0.3  # 批量处理效率提升

        predicted_fps = base_fps_value * size_factor * batch_factor
        predicted_latency = 1000 / predicted_fps if predicted_fps > 0 else 0  # 毫秒

        return {
            "fps": predicted_fps,
            "latency_ms": predicted_latency,
            "throughput_images_per_second": predicted_fps * batch_size,
            "device": device,
            "model_size": model_size,
            "input_size": input_size,
            "batch_size": batch_size,
        }

    def predict_resource_requirements(
        self, dataset_size: int, epochs: int, batch_size: int, model_size: str = "yolov8n", device: str = "cuda"
    ) -> Dict[str, Any]:
        """
        预测资源需求

        Args:
            dataset_size: 数据集大小
            epochs: 训练轮数
            batch_size: 批次大小
            model_size: 模型大小
            device: 设备类型

        Returns:
            资源需求预测
        """
        # GPU内存需求（GB）
        gpu_memory = {"yolov8n": 2.0, "yolov8s": 4.0, "yolov8m": 6.0, "yolov8l": 8.0, "yolov8x": 12.0}

        base_memory = gpu_memory.get(model_size, 4.0)

        # 批次大小影响
        memory_with_batch = base_memory * (1 + batch_size / 16)  # 假设batch_size=16为基准

        # 磁盘空间（检查点、日志等）
        model_size_mb = self.predict_model_size(model_size)["size_mb"]
        checkpoint_space = model_size_mb * epochs / 10  # 假设每10个epoch保存一次
        log_space = 0.1  # 日志空间（GB）
        total_disk = (checkpoint_space + log_space) / 1024  # GB

        return {
            "gpu_memory_gb": memory_with_batch,
            "cpu_memory_gb": memory_with_batch * 2,  # CPU通常需要更多内存
            "disk_space_gb": total_disk,
            "recommended_gpu": self._recommend_gpu(memory_with_batch),
            "estimated_cost": self._estimate_cost(dataset_size, epochs, device),
        }

    def _recommend_gpu(self, memory_gb: float) -> str:
        """推荐GPU"""
        if memory_gb <= 4:
            return "GTX 1660 / RTX 3050"
        elif memory_gb <= 6:
            return "RTX 3060 / RTX 4060"
        elif memory_gb <= 8:
            return "RTX 3070 / RTX 4070"
        elif memory_gb <= 12:
            return "RTX 3080 / RTX 4080"
        else:
            return "RTX 3090 / RTX 4090 / A100"

    def _estimate_cost(self, dataset_size: int, epochs: int, device: str) -> Dict[str, Any]:
        """估算成本"""
        # 简化实现，实际应该基于云服务价格
        if device == "cuda":
            # 假设GPU使用成本
            hours = self.predict_training_time(dataset_size, epochs, 16)["total_hours"]
            cost_per_hour = 0.5  # 假设每小时0.5美元
            total_cost = hours * cost_per_hour
        else:
            total_cost = 0  # CPU训练通常免费（本地）
            hours = 0

        return {"estimated_hours": hours, "estimated_cost_usd": total_cost, "currency": "USD"}

    def get_comprehensive_prediction(
        self,
        dataset_size: int,
        epochs: int,
        batch_size: int,
        model_size: str = "yolov8n",
        device: str = "cuda",
        input_size: int = 640,
    ) -> Dict[str, Any]:
        """
        获取综合预测

        Args:
            dataset_size: 数据集大小
            epochs: 训练轮数
            batch_size: 批次大小
            model_size: 模型大小
            device: 设备类型
            input_size: 输入图像尺寸

        Returns:
            综合预测结果
        """
        return {
            "training_time": self.predict_training_time(dataset_size, epochs, batch_size, model_size, device),
            "model_size": self.predict_model_size(model_size, input_size),
            "inference_speed": self.predict_inference_speed(model_size, device, input_size, batch_size),
            "resource_requirements": self.predict_resource_requirements(
                dataset_size, epochs, batch_size, model_size, device
            ),
            "recommendations": self._generate_recommendations(dataset_size, epochs, batch_size, model_size, device),
        }

    def _generate_recommendations(
        self, dataset_size: int, epochs: int, batch_size: int, model_size: str, device: str
    ) -> List[str]:
        """生成建议"""
        recommendations = []

        # 批次大小建议
        if batch_size < 8:
            recommendations.append("建议增加批次大小以提高训练效率")
        elif batch_size > 64:
            recommendations.append("批次大小较大，注意GPU内存限制")

        # 设备建议
        if device == "cpu" and dataset_size > 1000:
            recommendations.append("数据集较大，建议使用GPU加速训练")

        # 模型大小建议
        if dataset_size < 500 and model_size in ["yolov8l", "yolov8x"]:
            recommendations.append("数据集较小，建议使用较小的模型（yolov8n/s）以避免过拟合")

        return recommendations
