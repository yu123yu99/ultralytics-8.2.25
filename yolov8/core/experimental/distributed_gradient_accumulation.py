"""
分布式训练梯度累积支持
在多GPU环境下正确实现梯度累积
"""
from typing import Optional, Dict, Any
import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer
import logging

logger = logging.getLogger(__name__)


class DistributedGradientAccumulator:
    """
    分布式梯度累积管理器
    
    在多GPU训练中正确处理梯度累积，确保：
    1. 梯度正确归一化
    2. 跨GPU同步时机正确
    3. 有效batch size计算正确
    
    使用方法:
        >>> # 初始化分布式环境
        >>> dist.init_process_group(backend='nccl')
        >>> 
        >>> # 创建累积器
        >>> accumulator = DistributedGradientAccumulator(
        >>>     model=model,
        >>>     optimizer=optimizer,
        >>>     accumulation_steps=4,
        >>>     world_size=4  # 4个GPU
        >>> )
        >>> 
        >>> # 训练循环
        >>> for i, batch in enumerate(dataloader):
        >>>     loss = model(batch)
        >>>     accumulator.backward(loss)
        >>>     
        >>>     if accumulator.should_step():
        >>>         accumulator.step()
        >>>         accumulator.zero_grad()
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        accumulation_steps: int = 1,
        world_size: Optional[int] = None,
        adjust_lr: bool = True
    ):
        """
        初始化分布式梯度累积器
        
        Args:
            model: PyTorch模型（应该已经wrapped with DDP）
            optimizer: 优化器
            accumulation_steps: 累积步数
            world_size: GPU数量（None则自动检测）
            adjust_lr: 是否自动调整学习率
        """
        self.model = model
        self.optimizer = optimizer
        self.accumulation_steps = max(1, accumulation_steps)
        self.current_step = 0
        
        # 检测分布式环境
        self.is_distributed = dist.is_available() and dist.is_initialized()
        
        if self.is_distributed:
            self.world_size = world_size or dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            self.world_size = 1
            self.rank = 0
        
        # 计算有效batch size
        self.effective_multiplier = self.accumulation_steps * self.world_size
        
        # 保存原始学习率
        self.original_lrs = [group['lr'] for group in optimizer.param_groups]
        
        # 调整学习率
        if adjust_lr and self.accumulation_steps > 1:
            self._adjust_learning_rate()
        
        logger.info(
            f"分布式梯度累积已初始化: "
            f"world_size={self.world_size}, "
            f"accumulation_steps={self.accumulation_steps}, "
            f"effective_multiplier={self.effective_multiplier}x"
        )
    
    def _adjust_learning_rate(self):
        """调整学习率以补偿梯度累积"""
        for i, param_group in enumerate(self.optimizer.param_groups):
            # 仅根据累积步数调整，DDP已经处理了world_size
            new_lr = self.original_lrs[i] * self.accumulation_steps
            param_group['lr'] = new_lr
            
            if self.rank == 0:  # 仅主进程打印
                logger.debug(
                    f"参数组{i}: LR {self.original_lrs[i]:.6f} → {new_lr:.6f} "
                    f"(累积步数={self.accumulation_steps})"
                )
    
    def backward(self, loss: torch.Tensor):
        """
        反向传播（自动归一化损失）
        
        Args:
            loss: 损失值
        """
        # 归一化损失：除以累积步数
        # DDP会自动处理world_size的平均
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
        """
        执行优化器步骤
        
        在DDP环境下，梯度已经在backward中自动同步
        """
        # 梯度裁剪（如果需要）
        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        
        self.optimizer.step()
    
    def zero_grad(self):
        """清零梯度"""
        self.optimizer.zero_grad()
    
    def get_effective_batch_size(self, base_batch_size: int) -> int:
        """
        获取有效batch大小
        
        Args:
            base_batch_size: 单GPU的实际batch大小
            
        Returns:
            int: 有效batch大小
        """
        return base_batch_size * self.effective_multiplier
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取累积器统计信息
        
        Returns:
            Dict: 统计信息
        """
        return {
            'is_distributed': self.is_distributed,
            'world_size': self.world_size,
            'rank': self.rank,
            'accumulation_steps': self.accumulation_steps,
            'current_step': self.current_step,
            'effective_multiplier': self.effective_multiplier,
            'original_lrs': self.original_lrs,
            'current_lrs': [group['lr'] for group in self.optimizer.param_groups],
        }
    
    def synchronize(self):
        """跨GPU同步（等待所有进程）"""
        if self.is_distributed:
            dist.barrier()


def setup_distributed_training(
    rank: int,
    world_size: int,
    backend: str = 'nccl',
    init_method: str = 'env://'
) -> bool:
    """
    初始化分布式训练环境
    
    Args:
        rank: 当前进程的rank
        world_size: 总进程数
        backend: 分布式后端（'nccl', 'gloo'）
        init_method: 初始化方法
        
    Returns:
        bool: 是否成功
    """
    try:
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size
        )
        
        # 设置当前GPU
        torch.cuda.set_device(rank)
        
        logger.info(
            f"分布式训练已初始化: rank={rank}/{world_size}, backend={backend}"
        )
        return True
        
    except Exception as e:
        logger.error(f"分布式训练初始化失败: {e}", exc_info=True)
        return False


def create_distributed_gradient_accumulator(
    model: nn.Module,
    optimizer: Optimizer,
    config: Dict[str, Any]
) -> Optional[DistributedGradientAccumulator]:
    """
    从配置创建分布式梯度累积器
    
    配置示例:
        training:
          distributed:
            enabled: true
            backend: nccl
            world_size: 4
          gradient_accumulation_steps: 4
          adjust_lr_for_accumulation: true
    
    Args:
        model: PyTorch模型
        optimizer: 优化器
        config: 配置对象
        
    Returns:
        DistributedGradientAccumulator或None
    """
    accumulation_steps = config.get('training.gradient_accumulation_steps', default=1)
    
    if accumulation_steps <= 1:
        logger.info("梯度累积未启用")
        return None
    
    # 检查是否启用分布式
    distributed_enabled = config.get('training.distributed.enabled', default=False)
    
    if distributed_enabled:
        world_size = config.get('training.distributed.world_size', default=None)
    else:
        world_size = 1
    
    adjust_lr = config.get('training.adjust_lr_for_accumulation', default=True)
    
    return DistributedGradientAccumulator(
        model=model,
        optimizer=optimizer,
        accumulation_steps=accumulation_steps,
        world_size=world_size,
        adjust_lr=adjust_lr
    )


if __name__ == "__main__":
    # 使用示例
    print("分布式梯度累积模块")
    print("请在分布式训练脚本中使用此模块")
