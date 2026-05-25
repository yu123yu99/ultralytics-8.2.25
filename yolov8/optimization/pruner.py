"""
模型剪枝模块
负责模型剪枝(结构化剪枝、非结构化剪枝等)
"""
import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
from pathlib import Path
from typing import Optional, Any, Dict
from torch.utils.data import DataLoader

from .base import BaseOptimizer, load_yolo_model, get_config_value


class ModelPruner(BaseOptimizer):
    """
    模型剪枝器
    支持结构化剪枝、非结构化剪枝等
    """
    
    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None,
        yolo_class: Optional[Any] = None
    ):
        """初始化模型剪枝器"""
        super().__init__(model_path, logger, config_manager)
        self.model = load_yolo_model(model_path, logger, yolo_class)
        self._total_prunings = 0
    
    def optimize(
        self,
        pruning_ratio: Optional[float] = None,
        prune_type: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        执行剪枝操作
        
        Args:
            pruning_ratio: 剪枝比例
            prune_type: 剪枝类型
            **kwargs: 其他参数
            
        Returns:
            剪枝后的模型路径
        """
        if pruning_ratio is None:
            pruning_ratio = get_config_value(self.config, "optimization.pruning.sparsity", default=0.3)
        if prune_type is None:
            prune_type = get_config_value(self.config, "optimization.pruning.method", default='structured')
            if 'unstructured' in str(prune_type):
                prune_type = 'unstructured'
        
        return self.prune_model(
            pruning_ratio=pruning_ratio,
            prune_type=prune_type,
            **kwargs
        )
    
    def prune_model(
        self,
        pruning_ratio: float = 0.3,
        prune_type: str = 'structured',
        pruning_method: str = 'l1',
        save_path: Optional[str] = None,
        fine_tune: bool = False,
        fine_tune_epochs: int = 5
    ) -> str:
        """
        执行模型剪枝
        
        Args:
            pruning_ratio: 剪枝比例 (0-1)
            prune_type: 剪枝类型 ('structured' 或 'unstructured')
            pruning_method: 剪枝方法 ('l1', 'l2', 'random')
            save_path: 保存路径
            fine_tune: 是否微调
            fine_tune_epochs: 微调轮数
            
        Returns:
            剪枝后的模型路径
        """
        self.logger.info(f"开始模型剪枝 (比例: {pruning_ratio}, 类型: {prune_type})...")
        
        try:
            model = self.model.model
            
            # 执行剪枝
            if prune_type == 'structured':
                self._structured_pruning(model, pruning_ratio, pruning_method)
            else:
                self._unstructured_pruning(model, pruning_ratio, pruning_method)
            
            # 保存剪枝后的模型
            if save_path is None:
                save_path = self.model_path.replace('.pt', f'_pruned_{prune_type}.pt')
            
            torch.save(model.state_dict(), save_path)
            self.logger.info(f"剪枝后的模型已保存到: {save_path}")
            self.logger.info(f"剪枝后模型大小: {self.get_model_size(save_path):.2f} MB")
            
            self._total_prunings += 1
            return save_path
        
        except Exception as e:
            self.logger.error(f"模型剪枝失败: {e}", exc_info=True)
            return self.model_path
    
    def _structured_pruning(
        self,
        model: nn.Module,
        pruning_ratio: float,
        method: str = 'l1'
    ):
        """
        结构化剪枝
        
        Args:
            model: 模型
            pruning_ratio: 剪枝比例
            method: 剪枝方法
        """
        self.logger.info("执行结构化剪枝...")
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                if method == 'l1':
                    prune.ln_structured(
                        module,
                        name='weight',
                        amount=pruning_ratio,
                        n=1,
                        dim=0
                    )
                elif method == 'l2':
                    prune.ln_structured(
                        module,
                        name='weight',
                        amount=pruning_ratio,
                        n=2,
                        dim=0
                    )
                else:
                    prune.random_structured(
                        module,
                        name='weight',
                        amount=pruning_ratio,
                        dim=0
                    )
                
                # 使剪枝永久化
                prune.remove(module, 'weight')
    
    def _unstructured_pruning(
        self,
        model: nn.Module,
        pruning_ratio: float,
        method: str = 'l1'
    ):
        """
        非结构化剪枝
        
        Args:
            model: 模型
            pruning_ratio: 剪枝比例
            method: 剪枝方法
        """
        self.logger.info("执行非结构化剪枝...")
        
        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                parameters_to_prune.append((module, 'weight'))
        
        if method == 'l1':
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=pruning_ratio
            )
        else:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.RandomUnstructured,
                amount=pruning_ratio
            )
        
        # 使剪枝永久化
        for module, name in parameters_to_prune:
            prune.remove(module, name)
    
    def fine_tune_pruned_model(
        self,
        data_loader: DataLoader,
        epochs: int = 5,
        learning_rate: float = 1e-4
    ) -> torch.nn.Module:
        """
        对剪枝后的模型进行微调
        
        Args:
            data_loader: 微调数据加载器
            epochs: 微调轮数
            learning_rate: 学习率
            
        Returns:
            微调后的模型
        """
        self.logger.info(f"开始剪枝后模型微调,共{epochs}轮")
        
        # 设置设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.model.to(device)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.model.parameters(), lr=learning_rate)
        
        # 开始微调
        for epoch in range(epochs):
            self.model.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for i, data in enumerate(data_loader, 0):
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = self.model.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            epoch_loss = running_loss / len(data_loader) if len(data_loader) > 0 else 0.0
            epoch_acc = 100 * correct / total if total > 0 else 0.0
            self.logger.info(f"微调轮次 [{epoch+1}/{epochs}]")
            self.logger.info(f"  损失: {epoch_loss:.4f}")
            self.logger.info(f"  准确率: {epoch_acc:.2f}%")
        
        self.logger.info("模型微调完成")
        return self.model.model
    
    def pruning_pipeline(
        self,
        pruning_ratio: float = 0.3,
        pruning_type: str = 'unstructured',
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        完整的剪枝流水线
        
        Args:
            pruning_ratio: 剪枝比例
            pruning_type: 剪枝类型
            output_path: 输出路径
            
        Returns:
            剪枝结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("开始完整剪枝流水线")
        self.logger.info("=" * 60)
        
        # 1. 获取原始模型大小
        original_size = self.get_model_size()
        
        # 2. 执行剪枝
        if output_path is None:
            output_path = self.model_path.replace('.pt', '_pruned.pt')
        
        pruned_path = self.prune_model(
            pruning_ratio=pruning_ratio,
            prune_type=pruning_type,
            pruning_method='l1',
            save_path=output_path,
            fine_tune=False
        )
        
        # 3. 获取剪枝后的模型大小
        pruned_size = self.get_model_size(pruned_path)
        
        # 4. 计算压缩率
        compression_ratio = (original_size - pruned_size) / original_size * 100
        
        result = {
            'original_size_mb': original_size,
            'pruned_size_mb': pruned_size,
            'compression_ratio': compression_ratio,
            'pruned_model_path': pruned_path,
            'pruning_ratio': pruning_ratio,
            'pruning_type': pruning_type
        }
        
        self.logger.info("=" * 60)
        self.logger.info("剪枝流水线完成")
        self.logger.info(f"原始模型大小: {original_size:.2f} MB")
        self.logger.info(f"剪枝后模型大小: {pruned_size:.2f} MB")
        self.logger.info(f"压缩率: {compression_ratio:.2f}%")
        self.logger.info("=" * 60)
        
        return result
    
    def get_statistics(self) -> dict:
        """获取剪枝器统计信息"""
        stats = super().get_statistics()
        stats['total_prunings'] = self._total_prunings
        return stats


# 保留原有的ChannelPruner类以保持向后兼容
class ChannelPruner:
    """通道剪枝器(已废弃,请使用ModelPruner)"""
    
    def __init__(self, model: nn.Module):
        self.model = model

    def get_layer_scores(self, layer: nn.Module) -> torch.Tensor:
        """计算卷积层通道的重要性得分 (L1 范数)"""
        if isinstance(layer, nn.Conv2d):
            return torch.norm(layer.weight.data, p=1, dim=(1, 2, 3))
        return None

    def prune_layer(self, layer: nn.Module, amount: float = 0.3):
        """对单个层进行剪枝"""
        scores = self.get_layer_scores(layer)
        if scores is None:
            return
        
        num_prune = int(len(scores) * amount)
        _, indices = torch.topk(scores, num_prune, largest=False)
        
        mask = torch.ones_like(scores)
        mask[indices] = 0
        
        layer.weight.data *= mask.view(-1, 1, 1, 1)
        if layer.bias is not None:
             layer.bias.data *= mask

    def global_pruning(self, amount: float = 0.2):
        """全局剪枝逻辑控制"""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                self.prune_layer(module, amount)
        print(f"✓ 已完成全局剪枝,目标比例: {amount:.1%}")


Pruner = ModelPruner

__all__ = ["ModelPruner", "Pruner", "ChannelPruner"]
