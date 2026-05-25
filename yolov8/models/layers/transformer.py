"""
Transformer模块
包含Transformer相关的实现
"""

import torch
import torch.nn as nn
from .conv import Conv


class TransformerLayer(nn.Module):
    """
    Transformer层
    来自论文: https://arxiv.org/abs/2010.11929
    为了更好的性能，移除了LayerNorm层
    """

    def __init__(self, c, num_heads):
        """
        Args:
            c: 通道数
            num_heads: 注意力头数
        """
        super().__init__()
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)

    def forward(self, x):
        """前向传播"""
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        x = self.fc2(self.fc1(x)) + x
        return x


class TransformerBlock(nn.Module):
    """
    Vision Transformer块
    来自论文: https://arxiv.org/abs/2010.11929
    """

    def __init__(self, c1, c2, num_heads, num_layers):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            num_heads: 注意力头数
            num_layers: Transformer层数
        """
        super().__init__()
        self.conv = None
        if c1 != c2:
            self.conv = Conv(c1, c2)
        self.linear = nn.Linear(c2, c2)  # 可学习的位置编码
        self.tr = nn.Sequential(*(TransformerLayer(c2, num_heads) for _ in range(num_layers)))
        self.c2 = c2

    def forward(self, x):
        """前向传播"""
        if self.conv is not None:
            x = self.conv(x)
        b, _, w, h = x.shape
        p = x.flatten(2).permute(2, 0, 1)
        return self.tr(p + self.linear(p)).permute(1, 2, 0).reshape(b, self.c2, w, h)
