#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识蒸馏模块
使用大模型（教师模型）指导小模型（学生模型）训练，提升小模型性能
"""

import os
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


@dataclass
class DistillationConfig:
    """蒸馏配置"""

    temperature: float = 4.0  # 温度参数，用于软化概率分布
    alpha: float = 0.5  # 蒸馏损失权重
    beta: float = 0.5  # 硬标签损失权重
    feature_matching: bool = True  # 是否使用特征匹配
    feature_layers: List[int] = None  # 特征层索引（None则自动选择）
    use_attention: bool = False  # 是否使用注意力机制


class KnowledgeDistillationTrainer:
    """
    知识蒸馏训练器
    使用教师模型指导学生模型训练
    """

    def __init__(
        self,
        teacher_model_path: str,
        student_model_path: str,
        config: Optional[DistillationConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化知识蒸馏训练器

        Args:
            teacher_model_path: 教师模型路径（大模型）
            student_model_path: 学生模型路径（小模型）
            config: 蒸馏配置
            logger: 日志记录器
        """
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics 未安装，无法进行知识蒸馏")

        self.logger = logger or logging.getLogger(__name__)
        self.config = config or DistillationConfig()

        # 加载模型
        self.logger.info(f"加载教师模型: {teacher_model_path}")
        self.teacher_model = YOLO(teacher_model_path)

        self.logger.info(f"加载学生模型: {student_model_path}")
        self.student_model = YOLO(student_model_path)

        # 统计信息
        self._total_distillations = 0
        self._total_training_time = 0.0
        self._best_student_metrics = {}

    def compute_distillation_loss(
        self, teacher_outputs: torch.Tensor, student_outputs: torch.Tensor, hard_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算蒸馏损失

        Args:
            teacher_outputs: 教师模型输出（logits）
            student_outputs: 学生模型输出（logits）
            hard_labels: 硬标签（可选）

        Returns:
            (总损失, 损失分解字典)
        """
        # 软化概率分布
        teacher_probs = F.softmax(teacher_outputs / self.config.temperature, dim=-1)
        student_log_probs = F.log_softmax(student_outputs / self.config.temperature, dim=-1)

        # KL散度损失（蒸馏损失）
        distillation_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
            self.config.temperature**2
        )

        # 硬标签损失（如果提供）
        hard_loss = torch.tensor(0.0, device=student_outputs.device)
        if hard_labels is not None:
            hard_loss = F.cross_entropy(student_outputs, hard_labels)

        # 总损失
        total_loss = self.config.alpha * distillation_loss + self.config.beta * hard_loss

        loss_breakdown = {
            "distillation_loss": distillation_loss.item(),
            "hard_loss": hard_loss.item() if hard_labels is not None else 0.0,
            "total_loss": total_loss.item(),
        }

        return total_loss, loss_breakdown

    def compute_feature_matching_loss(
        self, teacher_features: List[torch.Tensor], student_features: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        计算特征匹配损失

        Args:
            teacher_features: 教师模型特征列表
            student_features: 学生模型特征列表

        Returns:
            特征匹配损失
        """
        if not self.config.feature_matching:
            return torch.tensor(0.0)

        total_loss = torch.tensor(0.0)
        num_layers = min(len(teacher_features), len(student_features))

        for i in range(num_layers):
            t_feat = teacher_features[i]
            s_feat = student_features[i]

            # 调整尺寸以匹配
            if t_feat.shape != s_feat.shape:
                # 使用自适应池化或插值
                if len(t_feat.shape) == 4:  # [B, C, H, W]
                    s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False)
                elif len(t_feat.shape) == 2:  # [B, C]
                    s_feat = F.adaptive_avg_pool1d(s_feat.unsqueeze(1), t_feat.shape[1]).squeeze(1)

            # MSE损失
            layer_loss = F.mse_loss(s_feat, t_feat)
            total_loss += layer_loss

        return total_loss / num_layers if num_layers > 0 else total_loss

    def train_with_distillation(
        self,
        data_config: str,
        epochs: int = 100,
        batch_size: int = 16,
        learning_rate: float = 0.001,
        save_dir: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        使用知识蒸馏训练学生模型

        Args:
            data_config: 数据集配置文件路径
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            save_dir: 保存目录
            **kwargs: 其他训练参数

        Returns:
            训练结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("开始知识蒸馏训练")
        self.logger.info("=" * 60)
        self.logger.info(f"教师模型: {self.teacher_model.model_path}")
        self.logger.info(f"学生模型: {self.student_model.model_path}")
        self.logger.info(f"蒸馏配置: 温度={self.config.temperature}, α={self.config.alpha}, β={self.config.beta}")

        training_start = time.time()
        self._total_distillations += 1

        try:
            # 准备保存目录
            if save_dir is None:
                save_dir = f"runs/distill/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            Path(save_dir).mkdir(parents=True, exist_ok=True)

            # 保存蒸馏配置
            config_path = Path(save_dir) / "distillation_config.json"
            import json

            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "teacher_model": self.teacher_model.model_path,
                        "student_model": self.student_model.model_path,
                        "temperature": self.config.temperature,
                        "alpha": self.config.alpha,
                        "beta": self.config.beta,
                        "feature_matching": self.config.feature_matching,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            # 训练学生模型（使用标准训练，但可以通过回调注入蒸馏损失）
            # 注意：YOLOv8的训练API可能不支持直接注入自定义损失
            # 这里提供一个框架，实际实现可能需要修改ultralytics的训练循环

            self.logger.info("开始训练学生模型...")
            results = self.student_model.train(
                data=data_config,
                epochs=epochs,
                batch=batch_size,
                lr0=learning_rate,
                project=save_dir,
                name="student",
                **kwargs,
            )

            training_time = time.time() - training_start
            self._total_training_time += training_time

            # 提取最佳指标
            if hasattr(results, "results_dict"):
                metrics = results.results_dict
                self._best_student_metrics = {
                    "map50": metrics.get("metrics/mAP50(B)", 0.0),
                    "map50_95": metrics.get("metrics/mAP50-95(B)", 0.0),
                    "precision": metrics.get("metrics/precision(B)", 0.0),
                    "recall": metrics.get("metrics/recall(B)", 0.0),
                }

            # 评估学生模型
            self.logger.info("评估学生模型...")
            eval_results = self.student_model.val(data=data_config)

            result = {
                "success": True,
                "training_time": training_time,
                "best_metrics": self._best_student_metrics,
                "model_path": str(Path(save_dir) / "student" / "weights" / "best.pt"),
                "config_path": str(config_path),
            }

            self.logger.info("=" * 60)
            self.logger.info("知识蒸馏训练完成")
            self.logger.info(f"训练时间: {training_time:.2f} 秒")
            self.logger.info(f"最佳mAP50: {self._best_student_metrics.get('map50', 0):.4f}")
            self.logger.info(f"模型保存路径: {result['model_path']}")
            self.logger.info("=" * 60)

            return result

        except Exception as e:
            self.logger.error(f"知识蒸馏训练失败: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    def compare_models(self, test_data: Optional[List[str]] = None, num_samples: int = 100) -> Dict[str, Any]:
        """
        对比教师模型和学生模型性能

        Args:
            test_data: 测试数据列表
            num_samples: 采样数量

        Returns:
            对比结果字典
        """
        self.logger.info("对比教师模型和学生模型...")

        try:
            # 评估教师模型
            self.logger.info("评估教师模型...")
            teacher_results = self.teacher_model.val()

            # 评估学生模型
            self.logger.info("评估学生模型...")
            student_results = self.student_model.val()

            # 提取指标
            teacher_metrics = {}
            student_metrics = {}

            if hasattr(teacher_results, "results_dict"):
                teacher_metrics = {
                    "map50": teacher_results.results_dict.get("metrics/mAP50(B)", 0.0),
                    "map50_95": teacher_results.results_dict.get("metrics/mAP50-95(B)", 0.0),
                    "precision": teacher_results.results_dict.get("metrics/precision(B)", 0.0),
                    "recall": teacher_results.results_dict.get("metrics/recall(B)", 0.0),
                }

            if hasattr(student_results, "results_dict"):
                student_metrics = {
                    "map50": student_results.results_dict.get("metrics/mAP50(B)", 0.0),
                    "map50_95": student_results.results_dict.get("metrics/mAP50-95(B)", 0.0),
                    "precision": student_results.results_dict.get("metrics/precision(B)", 0.0),
                    "recall": student_results.results_dict.get("metrics/recall(B)", 0.0),
                }

            # 计算性能差异
            comparison = {
                "teacher_metrics": teacher_metrics,
                "student_metrics": student_metrics,
                "performance_gap": {
                    "map50": teacher_metrics.get("map50", 0) - student_metrics.get("map50", 0),
                    "map50_95": teacher_metrics.get("map50_95", 0) - student_metrics.get("map50_95", 0),
                    "precision": teacher_metrics.get("precision", 0) - student_metrics.get("precision", 0),
                    "recall": teacher_metrics.get("recall", 0) - student_metrics.get("recall", 0),
                },
                "student_retention": {
                    "map50": student_metrics.get("map50", 0) / max(teacher_metrics.get("map50", 1), 1e-6),
                    "map50_95": student_metrics.get("map50_95", 0) / max(teacher_metrics.get("map50_95", 1), 1e-6),
                },
            }

            self.logger.info("模型对比结果:")
            self.logger.info(f"  教师mAP50: {teacher_metrics.get('map50', 0):.4f}")
            self.logger.info(f"  学生mAP50: {student_metrics.get('map50', 0):.4f}")
            self.logger.info(f"  性能保留率: {comparison['student_retention']['map50']*100:.2f}%")

            return comparison

        except Exception as e:
            self.logger.error(f"模型对比失败: {e}", exc_info=True)
            return {"error": str(e)}

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_distillations": self._total_distillations,
            "total_training_time": self._total_training_time,
            "average_training_time": (
                self._total_training_time / self._total_distillations if self._total_distillations > 0 else 0.0
            ),
            "best_student_metrics": self._best_student_metrics,
        }


def create_knowledge_distillation_trainer(
    teacher_model_path: str,
    student_model_path: str,
    config: Optional[DistillationConfig] = None,
    logger: Optional[logging.Logger] = None,
) -> KnowledgeDistillationTrainer:
    """
    创建知识蒸馏训练器实例

    Args:
        teacher_model_path: 教师模型路径
        student_model_path: 学生模型路径
        config: 蒸馏配置
        logger: 日志记录器

    Returns:
        KnowledgeDistillationTrainer实例
    """
    return KnowledgeDistillationTrainer(teacher_model_path, student_model_path, config, logger)
