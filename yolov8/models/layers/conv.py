"""
卷积层模块
包含各种卷积层的实现
"""

import math
import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """
    自动填充以保持'same'形状输出

    Args:
        k: 卷积核大小
        p: 填充大小（None则自动计算）
        d: 膨胀率

    Returns:
        填充大小
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """
    标准卷积层
    包含卷积、批归一化和激活函数
    """

    default_act = nn.SiLU()  # 默认激活函数

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            p: 填充（None则自动计算）
            g: 分组数
            d: 膨胀率
            act: 激活函数（True使用默认，False不使用，或传入nn.Module）
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """前向传播"""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """融合后的前向传播（用于推理优化）"""
        return self.act(self.conv(x))


class DWConv(Conv):
    """
    深度可分离卷积
    继承自Conv，使用分组卷积实现
    """

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            d: 膨胀率
            act: 激活函数
        """
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """
    深度可分离转置卷积
    用于上采样
    """

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            p1: 填充
            p2: 输出填充
        """
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class GhostConv(nn.Module):
    """
    Ghost卷积
    来自论文: https://github.com/huawei-noah/ghostnet
    使用更少的参数生成更多的特征图
    """

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            g: 分组数
            act: 激活函数
        """
        super().__init__()
        c_ = c2 // 2  # 隐藏通道数
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """前向传播"""
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class CrossConv(nn.Module):
    """
    交叉卷积下采样
    使用非对称卷积核
    """

    def __init__(self, c1, c2, k=3, s=1, g=1, e=1.0, shortcut=False):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            g: 分组数
            e: 扩展比例
            shortcut: 是否使用残差连接
        """
        super().__init__()
        c_ = int(c2 * e)  # 隐藏通道数
        self.cv1 = Conv(c1, c_, (1, k), (1, s))
        self.cv2 = Conv(c_, c2, (k, 1), (s, 1), g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """前向传播"""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
