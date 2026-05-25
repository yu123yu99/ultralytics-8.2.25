"""
Pooling模块
包含各种池化层的实现
"""

import torch
import torch.nn as nn
import warnings
from .conv import Conv


class SPP(nn.Module):
    """
    Spatial Pyramid Pooling (SPP) 层
    来自论文: https://arxiv.org/abs/1406.4729
    """

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 池化核大小元组
        """
        super().__init__()
        c_ = c1 // 2  # 隐藏通道数
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """前向传播"""
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 抑制torch 1.9.0 max_pool2d()警告
            return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF) 层
    YOLOv5的快速SPP实现，by Glenn Jocher
    等价于 SPP(k=(5, 9, 13))
    """

    def __init__(self, c1, c2, k=5):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 池化核大小
        """
        super().__init__()
        c_ = c1 // 2  # 隐藏通道数
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """前向传播"""
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 抑制torch 1.9.0 max_pool2d()警告
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))
