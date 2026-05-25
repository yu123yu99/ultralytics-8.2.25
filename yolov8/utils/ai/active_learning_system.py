#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主动学习系统 (Active Learning System)
实现完整的主动学习闭环：难例挖掘 → 样本选择 → 标注接口 → 增量训练
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from pathlib import Path
import json
from dataclasses import dataclass
from enum import Enum

class SamplingStrategy(Enum):
    """采样策略枚举"""
    UNCERTAINTY = "uncertainty"  # 不确定性采样
    MARGIN = "margin"  # 边界采样
    ENTROPY = "entropy"  # 熵采样
    RANDOM = "random"  # 随机采样
    DIVERSE = "diverse"  # 多样性采样

@dataclass
class Sample:
    """样本数据结构"""
    image_path: str
    features: Optional[np.ndarray] = None
    prediction: Optional[np.ndarray] = None
    confidence: float = 0.0
    uncertainty: float = 0.0
    margin: float = 0.0
    entropy: float = 0.0
    label: Optional[int] = None
    metadata: Optional[Dict] = None

class ActiveLearningSystem:
    """主动学习系统"""
    
    def __init__(self, model, initial_labeled_data, unlabeled_pool,
                 strategy: SamplingStrategy = SamplingStrategy.UNCERTAINTY,
                 budget_per_round: int = 100):
        """
        初始化主动学习系统
        Args:
            model: 训练模型
            initial_labeled_data: 初始有标签数据加载器
            unlabeled_pool: 未标注数据池路径列表
            strategy: 采样策略
            budget_per_round: 每轮标注预算（样本数）
        """
        self.model = model
        self.labeled_data = initial_labeled_data
        self.unlabeled_pool = unlabeled_pool
        self.strategy = strategy
        self.budget = budget_per_round
        
        self.current_round = 0
        self.labeling_history = []
    
    def compute_uncertainty(self, samples: List[Sample], device='cpu') -> List[Sample]:
        """
        计算样本的不确定性指标
        Args:
            samples: 样本列表
            device: 计算设备
        Returns:
            更新不确定性指标后的样本列表
        """
        self.model.eval()
        self.model.to(device)
        
        with torch.no_grad():
            for sample in samples:
                # 加载图像并预处理
                from PIL import Image
                import torchvision.transforms as transforms
                
                transform = transforms.Compose([
                    transforms.Resize((640, 640)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                
                img = Image.open(sample.image_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # 获取预测
                output = self.model(img_tensor)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                
                sample.prediction = probs
                sample.confidence = float(np.max(probs))
                
                # 计算不确定性指标
                # 1. 基础不确定性（1 - 最大概率）
                sample.uncertainty = 1.0 - sample.confidence
                
                # 2. 边界（Top-2 概率之差）
                sorted_probs = np.sort(probs)[::-1]
                if len(sorted_probs) >= 2:
                    sample.margin = float(sorted_probs[0] - sorted_probs[1])
                else:
                    sample.margin = float(sorted_probs[0])
                
                # 3. 熵
                sample.entropy = float(-np.sum(probs * np.log(probs + 1e-10)))
        
        return samples
    
    def select_samples(self, samples: List[Sample]) -> List[Sample]:
        """
        根据策略选择要标注的样本
        Args:
            samples: 候选样本列表
        Returns:
            选中的样本列表
        """
        if self.strategy == SamplingStrategy.UNCERTAINTY:
            # 选择不确定性最高的样本
            sorted_samples = sorted(samples, key=lambda x: x.uncertainty, reverse=True)
        elif self.strategy == SamplingStrategy.MARGIN:
            # 选择边界最小的样本（最接近决策边界）
            sorted_samples = sorted(samples, key=lambda x: x.margin)
        elif self.strategy == SamplingStrategy.ENTROPY:
            # 选择熵最大的样本
            sorted_samples = sorted(samples, key=lambda x: x.entropy, reverse=True)
        elif self.strategy == SamplingStrategy.RANDOM:
            # 随机选择
            sorted_samples = samples.copy()
            np.random.shuffle(sorted_samples)
        elif self.strategy == SamplingStrategy.DIVERSE:
            # 多样性选择（基于特征聚类）
            sorted_samples = self._diverse_selection(samples)
        else:
            raise ValueError(f"不支持的采样策略: {self.strategy}")
        
        # 返回前budget个样本
        selected = sorted_samples[:self.budget]
        print(f"  选择策略: {self.strategy.value}")
        print(f"  选中样本数: {len(selected)}")
        
        if len(selected) > 0:
            avg_uncertainty = np.mean([s.uncertainty for s in selected])
            avg_confidence = np.mean([s.confidence for s in selected])
            print(f"  平均不确定性: {avg_uncertainty:.4f}")
            print(f"  平均置信度: {avg_confidence:.4f}")
        
        return selected
    
    def _diverse_selection(self, samples: List[Sample], k: int = None) -> List[Sample]:
        """
        基于K-means聚类的多样性采样
        Args:
            samples: 候选样本
            k: 聚类数量（默认为budget）
        Returns:
            多样性选择的样本
        """
        if k is None:
            k = self.budget
        
        # 提取特征
        features = np.array([s.features for s in samples if s.features is not None])
        
        if len(features) == 0:
            # 如果没有特征，使用预测概率作为特征
            features = np.array([s.prediction for s in samples if s.prediction is not None])
        
        if len(features) < k:
            return samples[:len(features)]
        
        # K-means聚类
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)
        
        # 从每个聚类中选择最接近中心的样本
        selected = []
        for cluster_id in range(k):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_indices) > 0:
                # 计算到聚类中心的距离
                center = kmeans.cluster_centers_[cluster_id]
                distances = np.linalg.norm(features[cluster_indices] - center, axis=1)
                closest_idx = cluster_indices[np.argmin(distances)]
                selected.append(samples[closest_idx])
        
        return selected
    
    def request_labels(self, samples: List[Sample], labeling_func: Optional[Callable] = None) -> List[Sample]:
        """
        请求样本标注
        Args:
            samples: 待标注样本
            labeling_func: 标注函数（若为None则需要人工标注）
        Returns:
            标注后的样本
        """
        if labeling_func is not None:
            # 自动标注（用于模拟）
            for sample in samples:
                sample.label = labeling_func(sample.image_path)
        else:
            # 人工标注接口
            print("\n=== 需要人工标注 ===")
            print(f"请标注以下 {len(samples)} 个样本：")
            for i, sample in enumerate(samples):
                print(f"  [{i+1}/{len(samples)}] {sample.image_path}")
                # 这里可以集成GUI标注工具或外部标注平台
                # 示例：sample.label = input(f"输入标签: ")
        
        return samples
    
    def add_to_labeled_pool(self, samples: List[Sample]):
        """将新标注的样本添加到有标签数据池"""
        # 更新数据加载器
        # 实际实现需要重新创建DataLoader
        print(f"  新增 {len(samples)} 个标注样本到训练集")
        
        for sample in samples:
            self.labeling_history.append({
                'round': self.current_round,
                'image_path': sample.image_path,
                'label': sample.label,
                'uncertainty': sample.uncertainty,
                'confidence': sample.confidence
            })
    
    def retrain_model(self, epochs: int = 5, learning_rate: float = 0.001):
        """
        使用扩展后的标注数据增量训练模型
        Args:
            epochs: 训练轮数
            learning_rate: 学习率
        """
        print(f"\n开始增量训练 (epochs={epochs}, lr={learning_rate})...")
        
        # 这里应该实现实际的训练循环
        # 示例简化版本
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_idx, (data, target) in enumerate(self.labeled_data):
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(self.labeled_data)
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("增量训练完成")
    
    def run_active_learning_round(self, labeling_func: Optional[Callable] = None,
                                   retrain: bool = True, device='cpu'):
        """
        执行一轮主动学习
        Args:
            labeling_func: 标注函数（可选）
            retrain: 是否在标注后重新训练
            device: 计算设备
        """
        self.current_round += 1
        print(f"\n{'='*60}")
        print(f"主动学习第 {self.current_round} 轮")
        print(f"{'='*60}")
        
        # 1. 从未标注池中采样样本
        print(f"\n[1/4] 从未标注池采样候选样本...")
        candidate_samples = [Sample(image_path=path) for path in self.unlabeled_pool[:1000]]
        print(f"  候选样本数: {len(candidate_samples)}")
        
        # 2. 计算不确定性
        print(f"\n[2/4] 计算样本不确定性指标...")
        candidate_samples = self.compute_uncertainty(candidate_samples, device)
        
        # 3. 选择样本进行标注
        print(f"\n[3/4] 选择样本进行标注...")
        selected_samples = self.select_samples(candidate_samples)
        
        # 4. 请求标注
        print(f"\n[4/4] 请求样本标注...")
        labeled_samples = self.request_labels(selected_samples, labeling_func)
        
        # 5. 添加到标注池
        self.add_to_labeled_pool(labeled_samples)
        
        # 6. 更新未标注池
        selected_paths = {s.image_path for s in selected_samples}
        self.unlabeled_pool = [p for p in self.unlabeled_pool if p not in selected_paths]
        
        # 7. 重新训练模型
        if retrain:
            self.retrain_model()
        
        print(f"\n第 {self.current_round} 轮主动学习完成")
        print(f"剩余未标注样本: {len(self.unlabeled_pool)}")
        print(f"{'='*60}\n")
    
    def save_history(self, output_path: str):
        """保存标注历史"""
        with open(output_path, 'w') as f:
            json.dump(self.labeling_history, f, indent=2)
        print(f"标注历史已保存到: {output_path}")
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_rounds': self.current_round,
            'total_labeled': len(self.labeling_history),
            'remaining_unlabeled': len(self.unlabeled_pool),
            'strategy': self.strategy.value,
            'budget_per_round': self.budget
        }
