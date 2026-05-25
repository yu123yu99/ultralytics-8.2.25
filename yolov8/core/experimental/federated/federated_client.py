#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联邦学习客户端 (Federated Client)
支持本地模型梯度的提取、差分隐私加密与版本协同。
"""

import torch
import numpy as np
import hashlib
from typing import Dict, Any, Optional
from yolov8.utils.security import safe_torch_load

class FederatedClient:
    """联邦学习边缘节点客户端"""
    
    def __init__(self, model_path: str, privacy_epsilon: float = 0.1):
        """
        初始化联邦客户端
        Args:
            model_path: 本地权重路径
            privacy_epsilon: 差分隐私系数 (值越小隐私保护越强，但梯度误差越大)
        """
        self.model_path = model_path
        self.epsilon = privacy_epsilon

    def extract_gradients(self, old_state_dict: Dict[str, torch.Tensor], new_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        提取参数梯度 (权重差值) 并注入差分隐私噪声
        """
        gradients = {}
        for key in old_state_dict.keys():
            if key in new_state_dict and old_state_dict[key].shape == new_state_dict[key].shape:
                # 计算原始梯度
                diff = new_state_dict[key] - old_state_dict[key]
                
                # 🔴 核心：注入拉普拉斯噪声 (Differential Privacy)
                noise = torch.from_numpy(
                    np.random.laplace(0, 1.0 / self.epsilon, diff.shape)
                ).to(diff.device).to(diff.dtype)
                
                gradients[key] = diff + noise
        return gradients

    def get_model_fingerprint(self) -> str:
        """获取当前权重的物理指纹"""
        sha256_hash = hashlib.sha256()
        with open(self.model_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def apply_global_update(self, global_gradients: Dict[str, torch.Tensor], learning_rate: float = 0.1):
        """
        将全局联邦聚合后的梯度应用到本地模型 (聚合回退)
        """
        try:
            # 加载本地模型
            checkpoint = safe_torch_load(self.model_path, map_location='cpu')
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                state_dict = checkpoint['model'].state_dict() if hasattr(checkpoint['model'], 'state_dict') else checkpoint['model']
            else:
                state_dict = checkpoint if isinstance(checkpoint, dict) else checkpoint.state_dict()
            
            # 应用全局梯度更新
            for key in global_gradients.keys():
                if key in state_dict:
                    state_dict[key] = state_dict[key] + learning_rate * global_gradients[key]
            
            # 保存更新后的模型
            if isinstance(checkpoint, dict):
                if 'model' in checkpoint:
                    if hasattr(checkpoint['model'], 'load_state_dict'):
                        checkpoint['model'].load_state_dict(state_dict)
                    else:
                        checkpoint['model'] = state_dict
                else:
                    checkpoint = state_dict
            else:
                checkpoint = state_dict
                
            torch.save(checkpoint, self.model_path)
            return True
        except Exception as e:
            print(f"应用全局更新失败: {e}")
            return False

    def train_local_epoch(self, train_loader, model, criterion, optimizer, device='cpu'):
        """
        执行一轮本地训练
        Args:
            train_loader: 训练数据加载器
            model: 模型实例
            criterion: 损失函数
            optimizer: 优化器
            device: 训练设备
        Returns:
            训练损失和准确率
        """
        model.train()
        model.to(device)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy

    def prepare_update_package(self, old_state_dict: Dict[str, torch.Tensor], 
                               new_state_dict: Dict[str, torch.Tensor],
                               num_samples: int) -> Dict[str, Any]:
        """
        准备发送给服务器的更新包
        Args:
            old_state_dict: 训练前的模型状态
            new_state_dict: 训练后的模型状态
            num_samples: 本地训练样本数
        Returns:
            包含梯度、样本数和指纹的更新包
        """
        gradients = self.extract_gradients(old_state_dict, new_state_dict)
        fingerprint = self.get_model_fingerprint()
        
        return {
            'gradients': gradients,
            'num_samples': num_samples,
            'fingerprint': fingerprint,
            'epsilon': self.epsilon
        }
