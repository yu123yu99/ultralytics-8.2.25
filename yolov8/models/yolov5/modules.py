"""
YOLOv5其他模块
包含Classify等YOLOv5特定模块
"""

import torch
import torch.nn as nn
from ..layers.conv import Conv, autopad


class Classify(nn.Module):
    """
    YOLOv5 classification head
    YOLOv5分类头，将x(b,c1,20,20)转换为x(b,c2)
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, dropout_p=0.0):
        """
        Args:
            c1: 输入通道数
            c2: 输出类别数
            k: 卷积核大小
            s: 步长
            p: 填充
            g: 分组数
            dropout_p: Dropout概率
        """
        super().__init__()
        c_ = 1280  # efficientnet_b0 size
        self.conv = Conv(c1, c_, k, s, autopad(k, p), g)
        self.pool = nn.AdaptiveAvgPool2d(1)  # to x(b,c_,1,1)
        self.drop = nn.Dropout(p=dropout_p, inplace=True)
        self.linear = nn.Linear(c_, c2)  # to x(b,c2)

    def forward(self, x):
        """前向传播"""
        if isinstance(x, list):
            x = torch.cat(x, 1)
        return self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
