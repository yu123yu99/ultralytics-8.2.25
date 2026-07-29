"""
混合精度训练支持
使用PyTorch AMP加速训练，减少显存占用
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer

logger = logging.getLogger(__name__)


class MixedPrecisionTrainer:
    """
    混合精度训练器
    
    使用PyTorch自动混合精度(AMP)加速训练。
    
    使用方法:
        >>> trainer = MixedPrecisionTrainer(model, optimizer)
        >>> 
        >>> for batch in dataloader:
        >>>     loss = trainer.train_step(batch)
        >>>     
        >>>     if step % accumulation_steps == 0:
        >>>         trainer.optimizer_step()
        >>>         trainer.zero_grad()
    
    优势:
        - 训练速度提升2-3倍
        - 显存占用减少30-40%
        - 精度几乎无损失
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        enabled: bool = True,
        init_scale: float = 2.**16,
        growth_interval: int = 2000
    ):
        """
        初始化混合精度训练器
        
        Args:
            model: PyTorch模型
            optimizer: 优化器
            enabled: 是否启用AMP（默认True）
            init_scale: 初始损失缩放因子
            growth_interval: 缩放因子增长间隔
        """
        self.model = model
        self.optimizer = optimizer
        self.enabled = bool(enabled and torch.cuda.is_available())
        
        # 创建梯度缩放器
        if self.enabled:
            self.scaler = GradScaler(
                init_scale=init_scale,
                growth_interval=growth_interval
            )
            logger.info(
                f"混合精度训练已启用 (init_scale={init_scale}, "
                f"growth_interval={growth_interval})"
            )
        else:
            self.scaler = None
            if enabled:
                logger.info("CUDA 不可用，混合精度训练已自动回退到 FP32")
            logger.info("混合精度训练未启用（使用FP32）")
    
    def train_step(
        self,
        batch: Any,
        compute_loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    ) -> torch.Tensor:
        """
        执行一个训练步骤
        
        Args:
            batch: 批次数据
            compute_loss_fn: 计算损失的函数 (model, batch) -> loss
            
        Returns:
            loss: 损失值
        """
        if self.enabled:
            # 混合精度前向传播
            with autocast():
                loss = compute_loss_fn(self.model, batch)
        else:
            # FP32前向传播
            loss = compute_loss_fn(self.model, batch)
        
        # 反向传播
        self.backward(loss)
        
        return loss
    
    def backward(self, loss: torch.Tensor):
        """
        反向传播
        
        Args:
            loss: 损失值
        """
        if self.enabled:
            # 缩放损失，防止梯度下溢
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
    
    def optimizer_step(self):
        """执行优化器步骤"""
        if self.enabled:
            # 反缩放梯度，检查inf/nan
            self.scaler.step(self.optimizer)
            # 更新缩放因子
            self.scaler.update()
        else:
            self.optimizer.step()
    
    def zero_grad(self):
        """清零梯度"""
        self.optimizer.zero_grad()
    
    def state_dict(self) -> dict[str, Any]:
        """保存状态"""
        if self.enabled:
            return {
                'scaler': self.scaler.state_dict(),
                'enabled': self.enabled
            }
        return {'enabled': False}
    
    def load_state_dict(self, state_dict: dict[str, Any]):
        """加载状态"""
        if state_dict.get('enabled', False) and self.enabled:
            self.scaler.load_state_dict(state_dict['scaler'])
    
    def get_scale(self) -> float | None:
        """获取当前缩放因子"""
        if self.enabled:
            return self.scaler.get_scale()
        return None


def create_mixed_precision_trainer(
    model: nn.Module,
    optimizer: Optimizer,
    config: Mapping[str, Any] | Any,
) -> MixedPrecisionTrainer:
    """
    从配置创建混合精度训练器
    
    配置示例:
        training:
          mixed_precision:
            enabled: true
            init_scale: 65536.0
            growth_interval: 2000
    
    Args:
        model: PyTorch模型
        optimizer: 优化器
        config: 配置对象
        
    Returns:
        MixedPrecisionTrainer实例
    """
    enabled = _config_value(config, "training.mixed_precision.enabled", True)
    init_scale = _config_value(config, "training.mixed_precision.init_scale", 2.0**16)
    growth_interval = _config_value(config, "training.mixed_precision.growth_interval", 2000)
    
    return MixedPrecisionTrainer(
        model=model,
        optimizer=optimizer,
        enabled=enabled,
        init_scale=init_scale,
        growth_interval=growth_interval
    )


def _config_value(config: Any, key: str, default: Any) -> Any:
    """Read a dotted key from either a mapping or a ConfigManager-like object."""
    if isinstance(config, Mapping):
        if key in config:
            return config[key]
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return current

    getter = getattr(config, "get", None)
    if not callable(getter):
        return default
    try:
        return getter(key, default=default)
    except TypeError:
        return getter(key, default)


# 便捷函数
def train_with_amp(
    model: nn.Module,
    dataloader,
    optimizer: Optimizer,
    epochs: int = 10,
    device: str = 'cuda'
) -> nn.Module:
    """
    使用AMP训练模型（示例）
    
    Args:
        model: 模型
        dataloader: 数据加载器
        optimizer: 优化器
        epochs: 训练轮数
        device: 设备
        
    Returns:
        训练后的模型
    """
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")

    target_device = torch.device(device)
    model = model.to(target_device)
    trainer = MixedPrecisionTrainer(
        model,
        optimizer,
        enabled=target_device.type == "cuda",
    )
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        
        for batch in dataloader:
            # 训练步骤
            def compute_loss(m, current_batch):
                inputs = current_batch["image"].to(target_device)
                targets = current_batch["label"].to(target_device)
                outputs = m(inputs)
                return torch.nn.functional.cross_entropy(outputs, targets)

            trainer.zero_grad()
            loss = trainer.train_step(batch, compute_loss)
            
            # 优化
            trainer.optimizer_step()
            
            total_loss += loss.item()
            batch_count += 1
        
        if batch_count == 0:
            raise ValueError("dataloader must yield at least one batch")

        avg_loss = total_loss / batch_count
        scale = trainer.get_scale()
        scale_label = f"{scale:.0f}" if scale is not None else "FP32"
        logger.info(
            f"Epoch {epoch+1}/{epochs}, "
            f"Loss: {avg_loss:.4f}, "
            f"Scale: {scale_label}"
        )
    
    return model


if __name__ == "__main__":
    print("混合精度训练模块")
    print("使用AMP可将训练速度提升2-3倍！")
