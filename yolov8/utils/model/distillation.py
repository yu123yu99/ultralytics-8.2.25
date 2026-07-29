#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识蒸馏 (Knowledge Distillation) 损失组件
用于计算 Teacher 模型与 Student 模型之间的蒸馏损失。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    知识蒸馏损失实现
    支持：
    - Logits 蒸馏 (KL Divergence)
    - 特征图蒸馏 (Feature-based)
    """

    def __init__(self, temperature: float = 3.0, kd_weight: float = 1.0):
        super().__init__()
        self.temp = temperature
        self.kd_weight = kd_weight

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """
        计算 Logits 级别的 KL 散度损失
        """
        # 软目标蒸馏
        soft_targets = F.softmax(teacher_logits / self.temp, dim=-1)
        soft_prob = F.log_softmax(student_logits / self.temp, dim=-1)

        # KL 散度
        distillation_loss = F.kl_div(soft_prob, soft_targets, reduction="batchmean") * (self.temp**2)

        return distillation_loss * self.kd_weight


def get_distillation_loss(student_outputs, teacher_outputs, temperature=3.0, weight=1.0):
    """
    便捷接口：从 YOLO 模型输出中提取蒸馏损失（增强版：支持尺寸自适应）
    """
    if isinstance(student_outputs, (list, tuple)) and isinstance(teacher_outputs, (list, tuple)):
        total_loss = 0
        # 仅对匹配的尺度进行蒸馏
        for student_feature, teacher_feature in zip(student_outputs, teacher_outputs, strict=False):
            if isinstance(student_feature, torch.Tensor) and isinstance(teacher_feature, torch.Tensor):
                # 检查形状是否一致，不一致则进行插值调整
                aligned_teacher = teacher_feature
                if student_feature.shape != teacher_feature.shape:
                    aligned_teacher = F.interpolate(
                        teacher_feature,
                        size=student_feature.shape[2:],
                        mode='bilinear',
                        align_corners=False,
                    )
                
                # 展平进行全局 Logits 蒸馏
                s_flat = student_feature.view(student_feature.size(0), -1)
                t_flat = aligned_teacher.view(aligned_teacher.size(0), -1)
                
                # 确保最后一维大小一致
                if s_flat.size(-1) == t_flat.size(-1):
                    total_loss += F.kl_div(
                        F.log_softmax(s_flat / temperature, dim=-1),
                        F.softmax(t_flat / temperature, dim=-1),
                        reduction="batchmean",
                    ) * (temperature**2)
        return total_loss * weight
    return torch.tensor(0.0)
