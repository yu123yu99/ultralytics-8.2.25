#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中间层蒸馏(Intermediate Feature Distillation)

在现有知识蒸馏基础上，添加中间层特征匹配，
提升学生模型对教师模型中间表示的学习能力。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class LayerPair:
    """层对配置"""
    teacher_layer: str  # 教师模型层名称
    student_layer: str  # 学生模型层名称
    weight: float = 1.0  # 蒸馏权重
    match_type: str = 'mse'  # 匹配方式: 'mse', 'cosine', 'attention'


class FeatureExtractor(nn.Module):
    """特征提取器 - 使用hook提取中间层特征"""
    
    def __init__(self, model: nn.Module, layer_names: List[str]):
        super().__init__()
        self.model = model
        self.layer_names = layer_names
        self.features = {}
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向传播hook"""
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook
        
        for name, module in self.model.named_modules():
            if name in self.layer_names:
                hook = module.register_forward_hook(get_hook(name))
                self.hooks.append(hook)
    
    def forward(self, x):
        """前向传播并提取特征"""
        self.features = {}
        output = self.model(x)
        return output, self.features
    
    def remove_hooks(self):
        """移除所有hook"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class IntermediateDistillationLoss(nn.Module):
    """中间层蒸馏损失"""
    
    def __init__(
        self, 
        layer_pairs: List[LayerPair],
        align_channels: bool = True
    ):
        """
        Args:
            layer_pairs: 层对列表
            align_channels: 是否自动对齐通道数
        """
        super().__init__()
        self.layer_pairs = layer_pairs
        self.align_channels = align_channels
        
        # 通道对齐变换
        self.channel_aligners = nn.ModuleDict()
    
    def _get_or_create_aligner(
        self, 
        layer_name: str, 
        in_channels: int, 
       out_channels: int
    ) -> nn.Module:
        """获取或创建通道对齐层"""
        if layer_name not in self.channel_aligners:
            if in_channels != out_channels:
                # 1x1卷积对齐通道
                self.channel_aligners[layer_name] = nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, bias=False
                )
            else:
                self.channel_aligners[layer_name] = nn.Identity()
        
        return self.channel_aligners[layer_name]
    
    def compute_mse_loss(
        self, 
        teacher_feat: torch.Tensor, 
        student_feat: torch.Tensor
    ) -> torch.Tensor:
        """MSE特征匹配损失"""
        return F.mse_loss(student_feat, teacher_feat, reduction='mean')
    
    def compute_cosine_loss(
        self, 
        teacher_feat: torch.Tensor, 
        student_feat: torch.Tensor
    ) -> torch.Tensor:
        """余弦相似度特征匹配损失"""
        # 展平特征
        teacher_flat = teacher_feat.view(teacher_feat.size(0), -1)
        student_flat = student_feat.view(student_feat.size(0), -1)
        
        # 归一化
        teacher_norm = F.normalize(teacher_flat, p=2, dim=1)
        student_norm = F.normalize(student_flat, p=2, dim=1)
        
        # 余弦相似度 -> 损失（1 - similarity）
        cosine_sim = (teacher_norm * student_norm).sum(dim=1).mean()
        return 1 - cosine_sim
    
    def compute_attention_loss(
        self, 
        teacher_feat: torch.Tensor, 
        student_feat: torch.Tensor
    ) -> torch.Tensor:
        """注意力图匹配损失"""
        # 计算空间注意力图
        teacher_attn = teacher_feat.pow(2).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        student_attn = student_feat.pow(2).mean(dim=1, keepdim=True)
        
        # 归一化到[0, 1]
        teacher_attn = F.softmax(teacher_attn.view(teacher_attn.size(0), -1), dim=1)
        student_attn = F.softmax(student_attn.view(student_attn.size(0), -1), dim=1)
        
        # KL散度
        student_attn = teacher_attn.view_as(teacher_attn)
        return F.kl_div(
            student_attn.log(), 
            teacher_attn, 
            reduction='batchmean'
        )
    
    def forward(
        self, 
        teacher_features: Dict[str, torch.Tensor],
        student_features: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算中间层蒸馏损失
        
        Args:
            teacher_features: 教师模型特征 {layer_name: feature}
            student_features: 学生模型特征 {layer_name: feature}
        
        Returns:
            总损失和各层损失详情
        """
        total_loss = 0.0
        loss_details = {}
        
        for pair in self.layer_pairs:
            teacher_feat = teacher_features.get(pair.teacher_layer)
            student_feat = student_features.get(pair.student_layer)
            
            if teacher_feat is None or student_feat is None:
                continue
            
            # 通道对齐
            if self.align_channels and teacher_feat.shape[1] != student_feat.shape[1]:
                aligner = self._get_or_create_aligner(
                    pair.student_layer,
                    student_feat.shape[1],
                    teacher_feat.shape[1]
                ).to(student_feat.device)
                student_feat = aligner(student_feat)
            
            # 空间尺寸对齐（如果需要）
            if teacher_feat.shape[2:] != student_feat.shape[2:]:
                student_feat = F.interpolate(
                    student_feat, 
                    size=teacher_feat.shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # 计算损失
            if pair.match_type == 'mse':
                layer_loss = self.compute_mse_loss(teacher_feat, student_feat)
            elif pair.match_type == 'cosine':
                layer_loss = self.compute_cosine_loss(teacher_feat, student_feat)
            elif pair.match_type == 'attention':
                layer_loss = self.compute_attention_loss(teacher_feat, student_feat)
            else:
                raise ValueError(f"Unknown match type: {pair.match_type}")
            
            # 加权累加
            weighted_loss = pair.weight * layer_loss
            total_loss += weighted_loss
            
            loss_details[f"{pair.student_layer}→{pair.teacher_layer}"] = layer_loss.item()
        
        return total_loss, loss_details


class IntermediateDistillationTrainer:
    """中间层蒸馏训练器"""
    
    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        layer_pairs: List[LayerPair],
        output_alpha: float = 0.7,  # 输出蒸馏权重
        feature_beta: float = 0.3,  # 特征蒸馏权重
        temperature: float = 4.0,
        device='cuda'
    ):
        """
        Args:
            teacher_model: 教师模型
            student_model: 学生模型
            layer_pairs: 层对配置
            output_alpha: 输出层蒸馏权重
            feature_beta: 中间层蒸馏权重
            temperature: 蒸馏温度
            device: 设备
        """
        self.teacher_model = teacher_model.to(device)
        self.student_model = student_model.to(device)
        self.device = device
        
        # 教师模型设为评估模式
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        # 提取层名称
        teacher_layers = [p.teacher_layer for p in layer_pairs]
        student_layers = [p.student_layer for p in layer_pairs]
        
        # 创建特征提取器
        self.teacher_extractor = FeatureExtractor(self.teacher_model, teacher_layers)
        self.student_extractor = FeatureExtractor(self.student_model, student_layers)
        
        # 中间层蒸馏损失
        self.intermediate_loss = IntermediateDistillationLoss(layer_pairs)
        
        # 参数
        self.output_alpha = output_alpha
        self.feature_beta = feature_beta
        self.temperature = temperature
    
    def compute_output_distillation_loss(
        self, 
        teacher_output: torch.Tensor, 
        student_output: torch.Tensor
    ) -> torch.Tensor:
        """计算输出层KL散度蒸馏损失"""
        teacher_prob = F.softmax(teacher_output / self.temperature, dim=1)
        student_log_prob = F.log_softmax(student_output / self.temperature, dim=1)
        
        kl_loss = F.kl_div(student_log_prob, teacher_prob, reduction='batchmean')
        return kl_loss * (self.temperature ** 2)
    
    def train_step(
        self, 
        images: torch.Tensor, 
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        hard_loss_fn: nn.Module
    ) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            images: 输入图像
            labels: 标签
            optimizer: 优化器
            hard_loss_fn: 硬标签损失函数
        
        Returns:
            损失详情
        """
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # 前向传播
        with torch.no_grad():
            teacher_output, teacher_features = self.teacher_extractor(images)
        
        student_output, student_features = self.student_extractor(images)
        
        # 计算损失
        # 1. 硬标签损失
        hard_loss = hard_loss_fn(student_output, labels)
        
        # 2. 输出蒸馏损失
        output_distill_loss = self.compute_output_distillation_loss(
            teacher_output, student_output
        )
        
        # 3. 中间层蒸馏损失
        feature_distill_loss, feature_details = self.intermediate_loss(
            teacher_features, student_features
        )
        
        # 总损失
        total_loss = (
            (1 - self.output_alpha - self.feature_beta) * hard_loss +
            self.output_alpha * output_distill_loss +
            self.feature_beta * feature_distill_loss
        )
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 返回损失详情
        return {
            'total_loss': total_loss.item(),
            'hard_loss': hard_loss.item(),
            'output_distill_loss': output_distill_loss.item(),
            'feature_distill_loss': feature_distill_loss.item(),
            **feature_details
        }
    
    def __del__(self):
        """清理hook"""
        if hasattr(self, 'teacher_extractor'):
            self.teacher_extractor.remove_hooks()
        if hasattr(self, 'student_extractor'):
            self.student_extractor.remove_hooks()


def create_layer_pairs_preset(
    model_type: str = 'yolov8'
) -> List[LayerPair]:
    """
    创建预设的层对配置
    
    Args:
        model_type: 模型类型
    
    Returns:
        层对列表
    """
    if model_type == 'yolov8':
        return [
            LayerPair('model.9', 'model.6', weight=1.0, match_type='mse'),   # Backbone中间层
            LayerPair('model.15', 'model.12', weight=1.0, match_type='mse'),  # Neck层
            LayerPair('model.22', 'model.18', weight=0.5, match_type='attention'),  # 输出前层
        ]
    elif model_type == 'resnet':
        return [
            LayerPair('layer2', 'layer1', weight=1.0, match_type='mse'),
            LayerPair('layer3', 'layer2', weight=1.0, match_type='mse'),
            LayerPair('layer4', 'layer3', weight=1.5, match_type='attention'),
        ]
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# 使用示例
if __name__ == '__main__':
    # 创建教师和学生模型
    teacher = ...  # YOLOv8x
    student = ...  # YOLOv8n
    
    # 配置层对
    layer_pairs = [
        LayerPair('backbone.layer3', 'backbone.layer2', weight=1.0, match_type='mse'),
        LayerPair('neck.fpn3', 'neck.fpn2', weight=1.0, match_type='attention'),
    ]
    
    # 创建训练器
    trainer = IntermediateDistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        layer_pairs=layer_pairs,
        output_alpha=0.5,
        feature_beta=0.3
    )
    
    # 训练循环
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    for epoch in range(100):
        for images, labels in []:  # type: ignore
            losses = trainer.train_step(images, labels, optimizer, loss_fn)
            print(f"Epoch {epoch}, Losses: {losses}")
