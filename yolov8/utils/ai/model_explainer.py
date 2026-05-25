#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型解释性模块
提供Grad-CAM、注意力图、模型决策解释等功能
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging
from dataclasses import dataclass

try:
    from ultralytics import YOLO
    from ultralytics.utils.plotting import Annotator, colors
except ImportError:
    YOLO = None


@dataclass
class ExplanationResult:
    """解释结果"""

    heatmap: Optional[np.ndarray] = None
    attention_map: Optional[np.ndarray] = None
    prediction_summary: Optional[Dict[str, Any]] = None
    uncertainty_analysis: Optional[Dict[str, Any]] = None
    feature_importance: Optional[Dict[str, float]] = None


class ModelExplainer:
    """
    模型解释器
    提供模型决策的可视化和解释
    """

    def __init__(self, model_path: str, logger: Optional[logging.Logger] = None, target_layer: Optional[str] = None):
        """
        初始化模型解释器

        Args:
            model_path: 模型路径
            logger: 日志记录器
            target_layer: 目标层名称（用于Grad-CAM）
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path

        # 加载模型
        if YOLO is None:
            raise ImportError("ultralytics未安装，无法使用模型解释功能")

        try:
            self.model = YOLO(model_path)
            self.logger.info(f"模型已加载: {model_path}")
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise

        # 目标层（用于Grad-CAM）
        self.target_layer = target_layer

        # 统计信息
        self._total_explanations = 0
        self._gradcam_generated = 0
        self._attention_maps_generated = 0

    def explain_model_decision(
        self, image: np.ndarray, detections: List[Dict[str, Any]], model: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        解释模型决策

        Args:
            image: 输入图像
            detections: 检测结果列表
            model: 模型实例（可选）

        Returns:
            解释结果字典
        """
        if model is None:
            model = self.model

        self._total_explanations += 1

        # 计算预测摘要
        prediction_summary = self._compute_prediction_summary(detections)

        # 不确定性分析
        uncertainty_analysis = self._analyze_uncertainty(detections)

        # 特征重要性（简化版）
        feature_importance = self._compute_feature_importance(detections)

        return {
            "total_predictions": len(detections),
            "prediction_summary": prediction_summary,
            "uncertainty_analysis": uncertainty_analysis,
            "feature_importance": feature_importance,
        }

    def generate_gradcam(
        self, image_path: str, output_path: Optional[str] = None, target_class: Optional[int] = None
    ) -> Optional[str]:
        """
        生成Grad-CAM热力图

        Args:
            image_path: 图像路径
            output_path: 输出路径（可选）
            target_class: 目标类别ID（可选）

        Returns:
            输出路径（如果成功）
        """
        try:
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                self.logger.error(f"无法读取图像: {image_path}")
                return None

            # 执行预测
            results = self.model(image)

            if not results or len(results) == 0:
                self.logger.warning("未检测到目标，无法生成Grad-CAM")
                return None

            result = results[0]

            # 简化版Grad-CAM：基于检测框生成热力图
            heatmap = self._generate_simple_heatmap(image, result, target_class)

            # 叠加热力图
            heatmap_overlay = self._overlay_heatmap(image, heatmap)

            # 保存结果
            if output_path is None:
                output_path = str(Path(image_path).parent / f"gradcam_{Path(image_path).name}")

            cv2.imwrite(output_path, heatmap_overlay)
            self._gradcam_generated += 1
            self.logger.info(f"Grad-CAM已生成: {output_path}")

            return output_path

        except Exception as e:
            self.logger.error(f"生成Grad-CAM失败: {e}")
            return None

    def generate_attention_map(
        self, image_path: str, output_path: Optional[str] = None, blur_kernel: int = 21
    ) -> Optional[str]:
        """
        生成注意力图

        Args:
            image_path: 图像路径
            output_path: 输出路径（可选）
            blur_kernel: 高斯模糊核大小

        Returns:
            输出路径（如果成功）
        """
        try:
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                self.logger.error(f"无法读取图像: {image_path}")
                return None

            # 执行预测
            results = self.model(image)

            if not results or len(results) == 0:
                self.logger.warning("未检测到目标，无法生成注意力图")
                return None

            result = results[0]

            # 生成注意力图（基于检测置信度）
            attention_map = self._generate_attention_map_from_detections(image, result)

            # 应用高斯模糊
            if blur_kernel > 0:
                attention_map = cv2.GaussianBlur(attention_map, (blur_kernel, blur_kernel), 0)

            # 叠加注意力图
            attention_overlay = self._overlay_attention(image, attention_map)

            # 保存结果
            if output_path is None:
                output_path = str(Path(image_path).parent / f"attention_{Path(image_path).name}")

            cv2.imwrite(output_path, attention_overlay)
            self._attention_maps_generated += 1
            self.logger.info(f"注意力图已生成: {output_path}")

            return output_path

        except Exception as e:
            self.logger.error(f"生成注意力图失败: {e}")
            return None

    def _compute_prediction_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算预测摘要"""
        if not detections:
            return {"average_confidence": 0.0, "min_confidence": 0.0, "max_confidence": 0.0, "total_detections": 0}

        confidences = [d.get("confidence", 0.0) for d in detections]

        return {
            "average_confidence": np.mean(confidences),
            "min_confidence": np.min(confidences),
            "max_confidence": np.max(confidences),
            "total_detections": len(detections),
        }

    def _analyze_uncertainty(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析不确定性"""
        if not detections:
            return {"uncertainty_level": "high", "average_confidence": 0.0}

        confidences = [d.get("confidence", 0.0) for d in detections]
        avg_conf = np.mean(confidences)

        if avg_conf >= 0.8:
            uncertainty_level = "low"
        elif avg_conf >= 0.5:
            uncertainty_level = "medium"
        else:
            uncertainty_level = "high"

        return {
            "uncertainty_level": uncertainty_level,
            "average_confidence": avg_conf,
            "confidence_std": np.std(confidences),
        }

    def _compute_feature_importance(self, detections: List[Dict[str, Any]]) -> Dict[str, float]:
        """计算特征重要性（简化版）"""
        if not detections:
            return {}

        # 基于检测框大小和置信度计算重要性
        importance = {}
        for i, det in enumerate(detections):
            bbox = det.get("bbox", [])
            if len(bbox) == 4:
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                area = width * height
                conf = det.get("confidence", 0.0)
                importance[f"detection_{i}"] = area * conf

        return importance

    def _generate_simple_heatmap(
        self, image: np.ndarray, result: Any, target_class: Optional[int] = None
    ) -> np.ndarray:
        """生成简化的热力图"""
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)

        if hasattr(result, "boxes") and result.boxes is not None:
            boxes = result.boxes
            confidences = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
            classes = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy

            for i, (box, conf, cls) in enumerate(zip(xyxy, confidences, classes)):
                if target_class is not None and int(cls) != target_class:
                    continue

                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # 在检测框区域添加热力值
                heatmap[y1:y2, x1:x2] += conf

        # 归一化
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def _generate_attention_map_from_detections(self, image: np.ndarray, result: Any) -> np.ndarray:
        """从检测结果生成注意力图"""
        h, w = image.shape[:2]
        attention_map = np.zeros((h, w), dtype=np.float32)

        if hasattr(result, "boxes") and result.boxes is not None:
            boxes = result.boxes
            confidences = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy

            for box, conf in zip(xyxy, confidences):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # 在检测框区域添加注意力值
                attention_map[y1:y2, x1:x2] += conf

        # 归一化
        if attention_map.max() > 0:
            attention_map = attention_map / attention_map.max()

        return attention_map

    def _overlay_heatmap(self, image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """叠加热力图到图像"""
        # 转换为彩色热力图
        heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)

        # 叠加
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

        return overlay

    def _overlay_attention(self, image: np.ndarray, attention_map: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """叠加注意力图到图像"""
        # 转换为彩色注意力图
        attention_colored = cv2.applyColorMap((attention_map * 255).astype(np.uint8), cv2.COLORMAP_HOT)

        # 叠加
        overlay = cv2.addWeighted(image, 1 - alpha, attention_colored, alpha, 0)

        return overlay

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_explanations": self._total_explanations,
            "gradcam_generated": self._gradcam_generated,
            "attention_maps_generated": self._attention_maps_generated,
        }


def create_model_explainer(
    model_path: str, logger: Optional[logging.Logger] = None, target_layer: Optional[str] = None
) -> ModelExplainer:
    """
    创建模型解释器实例

    Args:
        model_path: 模型路径
        logger: 日志记录器
        target_layer: 目标层名称

    Returns:
        ModelExplainer实例
    """
    return ModelExplainer(model_path, logger, target_layer)
