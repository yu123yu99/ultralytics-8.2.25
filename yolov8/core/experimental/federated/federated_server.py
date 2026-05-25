#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联邦学习服务器 (Federated Server)
负责聚合多个客户端的模型更新，协调联邦学习流程。
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import time
from yolov8.utils.security import safe_torch_load

class FederatedServer:
    """联邦学习中心服务器"""
    
    def __init__(self, global_model_path: str, num_clients: int = 10, aggregation_method: str = 'fedavg'):
        """
        初始化联邦服务器
        Args:
            global_model_path: 全局模型路径
            num_clients: 客户端数量
            aggregation_method: 聚合方法 ('fedavg', 'fedprox', 'weighted')
        """
        self.global_model_path = Path(global_model_path)
        self.num_clients = num_clients
        self.aggregation_method = aggregation_method
        
        # 训练状态
        self.current_round = 0
        self.client_updates = []
        self.training_history = []
        
        # 加载全局模型
        self.global_state_dict = self._load_global_model()
    
    def _load_global_model(self) -> Dict[str, torch.Tensor]:
        """加载全局模型"""
        if self.global_model_path.exists():
            checkpoint = safe_torch_load(self.global_model_path, map_location='cpu')
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                return checkpoint['model'].state_dict() if hasattr(checkpoint['model'], 'state_dict') else checkpoint['model']
            elif isinstance(checkpoint, dict):
                return checkpoint
            else:
                return checkpoint.state_dict()
        else:
            raise FileNotFoundError(f"全局模型文件不存在: {self.global_model_path}")
    
    def receive_client_update(self, client_id: int, update_package: Dict[str, Any]):
        """
        接收客户端更新
        Args:
            client_id: 客户端ID
            update_package: 包含梯度、样本数等信息的更新包
        """
        self.client_updates.append({
            'client_id': client_id,
            'gradients': update_package['gradients'],
            'num_samples': update_package['num_samples'],
            'fingerprint': update_package.get('fingerprint', ''),
            'epsilon': update_package.get('epsilon', 0.1),
            'timestamp': time.time()
        })
        
        print(f"收到客户端 {client_id} 的更新 (样本数: {update_package['num_samples']})")
    
    def aggregate_updates(self) -> Dict[str, torch.Tensor]:
        """
        聚合客户端更新
        Returns:
            聚合后的全局梯度
        """
        if len(self.client_updates) == 0:
            raise ValueError("没有收到任何客户端更新")
        
        if self.aggregation_method == 'fedavg':
            return self._federated_averaging()
        elif self.aggregation_method == 'weighted':
            return self._weighted_aggregation()
        else:
            raise ValueError(f"不支持的聚合方法: {self.aggregation_method}")
    
    def _federated_averaging(self) -> Dict[str, torch.Tensor]:
        """
        联邦平均算法 (FedAvg)
        基于样本数量的加权平均
        """
        total_samples = sum(update['num_samples'] for update in self.client_updates)
        aggregated_gradients = {}
        
        # 获取所有参数键
        all_keys = set()
        for update in self.client_updates:
            all_keys.update(update['gradients'].keys())
        
        # 对每个参数进行加权平均
        for key in all_keys:
            weighted_grads = []
            
            for update in self.client_updates:
                if key in update['gradients']:
                    weight = update['num_samples'] / total_samples
                    weighted_grads.append(weight * update['gradients'][key])
            
            if weighted_grads:
                aggregated_gradients[key] = torch.stack(weighted_grads).sum(dim=0)
        
        print(f"  [FedAvg] 聚合了 {len(self.client_updates)} 个客户端的更新")
        print(f"  总样本数: {total_samples}")
        
        return aggregated_gradients
    
    def _weighted_aggregation(self) -> Dict[str, torch.Tensor]:
        """
        加权聚合（考虑数据质量）
        可以根据客户端的性能指标进行加权
        """
        # 当前简化实现：与FedAvg相同
        # 未来可以扩展：根据验证准确率等指标调整权重
        return self._federated_averaging()
    
    def update_global_model(self, global_gradients: Dict[str, torch.Tensor], learning_rate: float = 1.0):
        """
        使用聚合梯度更新全局模型
        Args:
            global_gradients: 聚合后的梯度
            learning_rate: 全局学习率
        """
        for key in global_gradients.keys():
            if key in self.global_state_dict:
                self.global_state_dict[key] = (
                    self.global_state_dict[key] + learning_rate * global_gradients[key]
                )
        
        # 保存更新后的全局模型
        torch.save({
            'model': self.global_state_dict,
            'round': self.current_round,
            'num_clients': len(self.client_updates),
            'timestamp': time.time()
        }, self.global_model_path)
        
        print(f"  全局模型已更新并保存到: {self.global_model_path}")
    
    def run_training_round(self, learning_rate: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        执行一轮联邦训练
        Args:
            learning_rate: 全局学习率
        Returns:
            更新后的全局模型状态
        """
        self.current_round += 1
        print(f"\n=== 开始第 {self.current_round} 轮联邦训练 ===")
        print(f"参与客户端数: {len(self.client_updates)}/{self.num_clients}")
        
        # 聚合客户端更新
        global_gradients = self.aggregate_updates()
        
        # 更新全局模型
        self.update_global_model(global_gradients, learning_rate)
        
        # 记录训练历史
        self.training_history.append({
            'round': self.current_round,
            'num_clients': len(self.client_updates),
            'timestamp': time.time()
        })
        
        # 清空客户端更新缓存
        self.client_updates = []
        
        print(f"=== 第 {self.current_round} 轮训练完成 ===\n")
        
        return self.global_state_dict
    
    def get_global_state(self) -> Dict[str, torch.Tensor]:
        """获取当前全局模型状态"""
        return self.global_state_dict.copy()
    
    def save_training_history(self, output_path: str):
        """保存训练历史到JSON文件"""
        with open(output_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        print(f"训练历史已保存到: {output_path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        return {
            'total_rounds': self.current_round,
            'num_clients': self.num_clients,
            'aggregation_method': self.aggregation_method,
            'global_model_path': str(self.global_model_path),
            'history': self.training_history
        }
