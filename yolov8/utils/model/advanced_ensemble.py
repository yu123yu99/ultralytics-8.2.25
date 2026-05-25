#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级模型融合模块
支持Stacking、Blending、动态权重学习等先进融合算法
"""

import os
import logging
import time
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict
import json


@dataclass
class ModelPrediction:
    """模型预测结果"""

    model_id: str
    boxes: np.ndarray  # (N, 4)
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,)
    confidence: float  # 模型置信度


@dataclass
class EnsembleWeights:
    """集成权重"""

    model_weights: Dict[str, float]  # 模型权重
    class_weights: Optional[Dict[int, Dict[str, float]]] = None  # 类别特定权重
    adaptive: bool = True  # 是否自适应调整


class AdvancedEnsemble:
    """
    高级模型集成器
    支持多种先进融合算法
    """

    def __init__(
        self, model_paths: List[str], fusion_method: str = "stacking", logger: Optional[logging.Logger] = None
    ):
        """
        初始化高级集成器

        Args:
            model_paths: 模型路径列表
            fusion_method: 融合方法 ('stacking', 'blending', 'weighted_learning', 'dynamic')
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_paths = model_paths
        self.fusion_method = fusion_method

        # 加载模型
        self.models = []
        self._load_models()

        # 权重
        self.weights = EnsembleWeights(
            model_weights={f"model_{i}": 1.0 / len(self.models) for i in range(len(self.models))}, adaptive=True
        )

        # 性能历史（用于动态权重调整）
        self.performance_history: Dict[str, List[float]] = defaultdict(list)

        # 统计信息
        self._total_predictions = 0
        self._total_fusion_time = 0.0

    def _load_models(self):
        """加载所有模型"""
        try:
            from ultralytics import YOLO

            for i, model_path in enumerate(self.model_paths):
                try:
                    model = YOLO(model_path)
                    self.models.append(model)
                    self.logger.info(f"✓ 已加载模型 {i+1}: {Path(model_path).name}")
                except Exception as e:
                    self.logger.warning(f"加载模型失败 {model_path}: {e}")

            if not self.models:
                raise ValueError("没有成功加载任何模型")

        except ImportError:
            raise ImportError("ultralytics未安装，无法使用集成功能")

    def predict(self, source: Any, conf: float = 0.25, iou: float = 0.45, **kwargs) -> Any:
        """
        使用集成模型进行预测

        Args:
            source: 输入源
            conf: 置信度阈值
            iou: IoU阈值
            **kwargs: 其他参数

        Returns:
            融合后的预测结果
        """
        start_time = time.time()

        # 获取所有模型的预测
        predictions = []
        for i, model in enumerate(self.models):
            try:
                result = model.predict(source, conf=conf, iou=iou, verbose=False, **kwargs)
                if result and len(result) > 0:
                    pred = self._extract_prediction(result[0], f"model_{i}")
                    if pred:
                        predictions.append(pred)
            except Exception as e:
                self.logger.warning(f"模型 {i} 预测失败: {e}")

        if not predictions:
            return None

        # 根据融合方法融合结果
        if self.fusion_method == "stacking":
            fused_result = self._stacking_fusion(predictions, conf, iou)
        elif self.fusion_method == "blending":
            fused_result = self._blending_fusion(predictions, conf, iou)
        elif self.fusion_method == "weighted_learning":
            fused_result = self._weighted_learning_fusion(predictions, conf, iou)
        elif self.fusion_method == "dynamic":
            fused_result = self._dynamic_fusion(predictions, conf, iou)
        else:
            # 默认使用加权平均
            fused_result = self._weighted_average_fusion(predictions, conf, iou)

        # 更新性能历史
        fusion_time = time.time() - start_time
        self._total_predictions += 1
        self._total_fusion_time += fusion_time

        # 动态调整权重
        if self.weights.adaptive:
            self._update_adaptive_weights(predictions)

        return fused_result

    def _extract_prediction(self, result: Any, model_id: str) -> Optional[ModelPrediction]:
        """从结果中提取预测信息"""
        try:
            if result.boxes is None or len(result.boxes) == 0:
                return None

            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            avg_confidence = float(np.mean(scores)) if len(scores) > 0 else 0.0

            return ModelPrediction(
                model_id=model_id, boxes=boxes, scores=scores, classes=classes, confidence=avg_confidence
            )
        except Exception as e:
            self.logger.warning(f"提取预测失败: {e}")
            return None

    def _stacking_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """
        Stacking融合（使用元学习器）

        Args:
            predictions: 预测列表
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            融合结果
        """
        # 简化实现：使用加权投票作为元学习器
        return self._weighted_voting_fusion(predictions, conf, iou)

    def _blending_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """
        Blending融合（加权平均）

        Args:
            predictions: 预测列表
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            融合结果
        """
        # 收集所有检测框
        all_boxes = []
        all_scores = []
        all_classes = []
        all_weights = []

        for pred in predictions:
            weight = self.weights.model_weights.get(pred.model_id, 1.0 / len(predictions))

            for i in range(len(pred.boxes)):
                all_boxes.append(pred.boxes[i])
                all_scores.append(pred.scores[i] * weight)  # 加权置信度
                all_classes.append(pred.classes[i])
                all_weights.append(weight)

        if not all_boxes:
            return None

        # 应用NMS
        fused_boxes, fused_scores, fused_classes = self._apply_nms(
            np.array(all_boxes), np.array(all_scores), np.array(all_classes), iou
        )

        # 返回第一个模型的结果格式（简化）
        return self._create_result_format(fused_boxes, fused_scores, fused_classes, predictions[0].model_id)

    def _weighted_learning_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """
        加权学习融合（基于历史性能学习权重）

        Args:
            predictions: 预测列表
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            融合结果
        """
        # 根据历史性能调整权重
        adjusted_weights = {}
        for pred in predictions:
            model_id = pred.model_id
            base_weight = self.weights.model_weights.get(model_id, 1.0 / len(predictions))

            # 基于历史性能调整
            if model_id in self.performance_history:
                avg_performance = np.mean(self.performance_history[model_id][-10:])  # 最近10次
                adjusted_weights[model_id] = base_weight * (1.0 + avg_performance)
            else:
                adjusted_weights[model_id] = base_weight

        # 归一化权重
        total_weight = sum(adjusted_weights.values())
        if total_weight > 0:
            adjusted_weights = {k: v / total_weight for k, v in adjusted_weights.items()}

        # 使用调整后的权重进行融合
        return self._weighted_average_fusion_with_weights(predictions, adjusted_weights, conf, iou)

    def _dynamic_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """
        动态融合（根据当前预测质量动态调整）

        Args:
            predictions: 预测列表
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            融合结果
        """
        # 评估每个模型的当前预测质量
        model_qualities = {}
        for pred in predictions:
            # 质量 = 检测数量 * 平均置信度
            quality = len(pred.boxes) * pred.confidence
            model_qualities[pred.model_id] = quality

        # 根据质量动态调整权重
        total_quality = sum(model_qualities.values())
        if total_quality > 0:
            dynamic_weights = {model_id: quality / total_quality for model_id, quality in model_qualities.items()}
        else:
            dynamic_weights = {pred.model_id: 1.0 / len(predictions) for pred in predictions}

        # 使用动态权重融合
        return self._weighted_average_fusion_with_weights(predictions, dynamic_weights, conf, iou)

    def _weighted_average_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """加权平均融合"""
        return self._weighted_average_fusion_with_weights(predictions, self.weights.model_weights, conf, iou)

    def _weighted_average_fusion_with_weights(
        self, predictions: List[ModelPrediction], weights: Dict[str, float], conf: float, iou: float
    ) -> Any:
        """使用指定权重的加权平均融合"""
        all_boxes = []
        all_scores = []
        all_classes = []

        for pred in predictions:
            weight = weights.get(pred.model_id, 1.0 / len(predictions))

            for i in range(len(pred.boxes)):
                if pred.scores[i] >= conf:
                    all_boxes.append(pred.boxes[i])
                    all_scores.append(pred.scores[i] * weight)
                    all_classes.append(pred.classes[i])

        if not all_boxes:
            return None

        # 应用NMS
        fused_boxes, fused_scores, fused_classes = self._apply_nms(
            np.array(all_boxes), np.array(all_scores), np.array(all_classes), iou
        )

        return self._create_result_format(fused_boxes, fused_scores, fused_classes, predictions[0].model_id)

    def _weighted_voting_fusion(self, predictions: List[ModelPrediction], conf: float, iou: float) -> Any:
        """加权投票融合"""
        # 对每个检测框进行投票
        detection_votes = defaultdict(lambda: {"count": 0, "total_conf": 0.0, "boxes": []})

        for pred in predictions:
            weight = self.weights.model_weights.get(pred.model_id, 1.0 / len(predictions))

            for i in range(len(pred.boxes)):
                if pred.scores[i] < conf:
                    continue

                # 创建检测键（基于位置和类别）
                box = pred.boxes[i]
                cls = pred.classes[i]
                key = f"{cls}_{int(box[0])}_{int(box[1])}"

                detection_votes[key]["count"] += 1
                detection_votes[key]["total_conf"] += pred.scores[i] * weight
                detection_votes[key]["boxes"].append(box)

        # 只保留投票数 >= 2 的检测
        fused_boxes = []
        fused_scores = []
        fused_classes = []

        for key, vote_data in detection_votes.items():
            if vote_data["count"] >= 2:  # 至少2个模型同意
                avg_conf = vote_data["total_conf"] / vote_data["count"]
                avg_box = np.mean(vote_data["boxes"], axis=0)

                fused_boxes.append(avg_box)
                fused_scores.append(avg_conf)
                fused_classes.append(int(key.split("_")[0]))

        if not fused_boxes:
            return None

        return self._create_result_format(
            np.array(fused_boxes), np.array(fused_scores), np.array(fused_classes), predictions[0].model_id
        )

    def _apply_nms(
        self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        应用非极大值抑制

        Args:
            boxes: 边界框数组
            scores: 分数数组
            classes: 类别数组
            iou_threshold: IoU阈值

        Returns:
            过滤后的框、分数、类别
        """
        if len(boxes) == 0:
            return np.array([]), np.array([]), np.array([])

        # 简化NMS实现
        try:
            from ultralytics.utils.ops import non_max_suppression

            # 转换为YOLO格式
            pred = np.zeros((len(boxes), 6))
            pred[:, :4] = boxes
            pred[:, 4] = scores
            pred[:, 5] = classes

            # 应用NMS
            keep = non_max_suppression(pred, conf_thres=0.0, iou_thres=iou_threshold, max_det=300)

            if len(keep) > 0:
                keep = keep[0]
                return boxes[keep], scores[keep], classes[keep]
            else:
                return np.array([]), np.array([]), np.array([])

        except ImportError:
            # 简化实现：只保留最高分的检测
            sorted_indices = np.argsort(scores)[::-1]
            return boxes[sorted_indices[:10]], scores[sorted_indices[:10]], classes[sorted_indices[:10]]

    def _create_result_format(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, model_id: str) -> Any:
        """创建结果格式（简化，返回字典）"""
        return {
            "boxes": boxes,
            "scores": scores,
            "classes": classes,
            "model_id": model_id,
            "num_detections": len(boxes),
        }

    def _update_adaptive_weights(self, predictions: List[ModelPrediction]):
        """更新自适应权重"""
        # 基于当前预测质量更新权重
        total_quality = sum(pred.confidence * len(pred.boxes) for pred in predictions)

        if total_quality > 0:
            for pred in predictions:
                quality = pred.confidence * len(pred.boxes)
                performance = quality / total_quality

                # 记录性能
                self.performance_history[pred.model_id].append(performance)
                if len(self.performance_history[pred.model_id]) > 100:
                    self.performance_history[pred.model_id] = self.performance_history[pred.model_id][-100:]

                # 更新权重（使用指数移动平均）
                current_weight = self.weights.model_weights.get(pred.model_id, 1.0 / len(predictions))
                new_weight = 0.9 * current_weight + 0.1 * performance
                self.weights.model_weights[pred.model_id] = new_weight

            # 归一化权重
            total_weight = sum(self.weights.model_weights.values())
            if total_weight > 0:
                self.weights.model_weights = {k: v / total_weight for k, v in self.weights.model_weights.items()}

    def learn_weights(
        self, validation_images: List[str], validation_labels: Optional[List[str]] = None, epochs: int = 10
    ):
        """
        学习最优权重（基于验证集）

        Args:
            validation_images: 验证图像列表
            validation_labels: 验证标签列表（可选）
            epochs: 学习轮数
        """
        self.logger.info(f"开始学习集成权重: {len(validation_images)} 个验证样本")

        # 简化实现：基于验证集性能调整权重
        model_performances = defaultdict(list)

        for img_path in validation_images[:20]:  # 限制数量
            predictions = []
            for i, model in enumerate(self.models):
                try:
                    result = model.predict(img_path, verbose=False)
                    if result and len(result) > 0:
                        pred = self._extract_prediction(result[0], f"model_{i}")
                        if pred:
                            predictions.append(pred)
                except Exception as e:
                    self.logger.warning(f"模型 {i} 预测失败: {e}")

            # 评估每个模型的性能（简化：基于检测数量和质量）
            for pred in predictions:
                performance = pred.confidence * len(pred.boxes)
                model_performances[pred.model_id].append(performance)

        # 更新权重
        for model_id, performances in model_performances.items():
            avg_performance = np.mean(performances) if performances else 0.0
            self.weights.model_weights[model_id] = avg_performance

        # 归一化
        total_weight = sum(self.weights.model_weights.values())
        if total_weight > 0:
            self.weights.model_weights = {k: v / total_weight for k, v in self.weights.model_weights.items()}

        self.logger.info(f"权重学习完成: {self.weights.model_weights}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_predictions": self._total_predictions,
            "average_fusion_time": (
                self._total_fusion_time / self._total_predictions if self._total_predictions > 0 else 0.0
            ),
            "model_weights": self.weights.model_weights,
            "model_count": len(self.models),
        }


def create_advanced_ensemble(
    model_paths: List[str], fusion_method: str = "stacking", logger: Optional[logging.Logger] = None
) -> AdvancedEnsemble:
    """
    创建高级集成器实例

    Args:
        model_paths: 模型路径列表
        fusion_method: 融合方法
        logger: 日志记录器

    Returns:
        AdvancedEnsemble实例
    """
    return AdvancedEnsemble(model_paths, fusion_method, logger)
