"""
训练梯度累积支持
允许使用小batch_size模拟大batch训练效果
"""
from typing import Optional, Dict, Any
import torch
from torch import nn
from torch.optim import Optimizer
import logging

logger = logging.getLogger(__name__)


class GradientAccumulator:
    """
    梯度累积管理器
    
    使用方法:
        >>> accumulator = GradientAccumulator(
        >>>     model=model,
        >>>     optimizer=optimizer,
        >>>     accumulation_steps=4
        >>> )
        >>> 
        >>> for i, batch in enumerate(dataloader):
        >>>     loss = model(batch)
        >>>     accumulator.backward(loss)
        >>>     
        >>>     if accumulator.should_step():
        >>>         accumulator.step()
        >>>         accumulator.zero_grad()
    
    优势:
        - 显存受限时模拟大batch训练
        - 自动归一化损失
        - 自动调整学习率（可选）
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        accumulation_steps: int = 1,
        adjust_lr: bool = True
    ):
        """
        初始化梯度累积器
        
        Args:
            model: PyTorch模型
            optimizer: 优化器
            accumulation_steps: 累积步数，默认1（不累积）
            adjust_lr: 是否自动调整学习率，默认True
        """
        self.model = model
        self.optimizer = optimizer
        self.accumulation_steps = max(1, accumulation_steps)
        self.current_step = 0
        
        # 保存原始学习率
        self.original_lrs = [group['lr'] for group in optimizer.param_groups]
        
        # 如果使用累积，调整学习率
        if adjust_lr and self.accumulation_steps > 1:
            self._adjust_learning_rate()
            logger.info(
                f"梯度累积已启用: {self.accumulation_steps}步, "
                f"学习率已调整为原来的{self.accumulation_steps}倍"
            )
    
    def _adjust_learning_rate(self):
        """调整学习率以补偿梯度累积"""
        for i, param_group in enumerate(self.optimizer.param_groups):
            new_lr = self.original_lrs[i] * self.accumulation_steps
            param_group['lr'] = new_lr
            logger.debug(f"参数组{i}: LR {self.original_lrs[i]:.6f} → {new_lr:.6f}")
    
    def backward(self, loss: torch.Tensor):
        """
        反向传播（自动归一化损失）
        
        Args:
            loss: 损失值
        """
        # 归一化损失
        normalized_loss = loss / self.accumulation_steps
        normalized_loss.backward()
        self.current_step += 1
    
    def should_step(self) -> bool:
        """
        判断是否应该执行optimizer.step()
        
        Returns:
            bool: True表示应该更新参数
        """
        return self.current_step % self.accumulation_steps == 0
    
    def step(self):
        """执行优化器步骤"""
        self.optimizer.step()
    
    def zero_grad(self):
        """清零梯度"""
        self.optimizer.zero_grad()
        # 重置步数计数器（可选，取决于使用场景）
        # self.current_step = 0
    
    def get_effective_batch_size(self, base_batch_size: int) -> int:
        """
        获取有效batch大小
        
        Args:
            base_batch_size: 实际batch大小
            
        Returns:
            int: 有效batch大小（base_batch_size * accumulation_steps）
        """
        return base_batch_size * self.accumulation_steps
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取累积器统计信息
        
        Returns:
            Dict: 包含累积步数、当前步数、学习率等信息
        """
        return {
            'accumulation_steps': self.accumulation_steps,
            'current_step': self.current_step,
            'original_lrs': self.original_lrs,
            'current_lrs': [group['lr'] for group in self.optimizer.param_groups],
        }


def create_gradient_accumulator(
    model: nn.Module,
    optimizer: Optimizer,
    config: Dict[str, Any]
) -> Optional[GradientAccumulator]:
    """
    从配置创建梯度累积器
    
    配置示例:
        training:
          gradient_accumulation_steps: 4  # 累积4步
          adjust_lr_for_accumulation: true
    
    Args:
        model: PyTorch模型
        optimizer: 优化器
        config: 配置对象（支持.get()方法）
        
    Returns:
        GradientAccumulator或None（如果accumulation_steps=1）
    """
    accumulation_steps = config.get('training.gradient_accumulation_steps', default=1)
    
    if accumulation_steps <= 1:
        logger.info("梯度累积未启用 (accumulation_steps=1)")
        return None
    
    adjust_lr = config.get('training.adjust_lr_for_accumulation', default=True)
    
    return GradientAccumulator(
        model=model,
        optimizer=optimizer,
        accumulation_steps=accumulation_steps,
        adjust_lr=adjust_lr
    )
