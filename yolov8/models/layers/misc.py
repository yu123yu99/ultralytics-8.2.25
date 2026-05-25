"""
其他基础模块
包含Focus、Contract、Expand、Concat、Proto等辅助模块
"""

import torch
import torch.nn as nn
from .conv import Conv


class Focus(nn.Module):
    """
    Focus模块 - 将宽高信息聚焦到通道空间
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            k: 卷积核大小
            s: 步长
            p: 填充
            g: 分组数
            act: 激活函数
        """
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)

    def forward(self, x):
        """
        前向传播
        x(b,c,w,h) -> y(b,4c,w/2,h/2)
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))


class Contract(nn.Module):
    """
    Contract模块 - 将宽高压缩到通道
    例如: x(1,64,80,80) -> x(1,256,40,40)
    """

    def __init__(self, gain=2):
        """
        Args:
            gain: 压缩倍数
        """
        super().__init__()
        self.gain = gain

    def forward(self, x):
        """前向传播"""
        b, c, h, w = x.size()
        s = self.gain
        x = x.view(b, c, h // s, s, w // s, s)  # x(1,64,40,2,40,2)
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()  # x(1,2,2,64,40,40)
        return x.view(b, c * s * s, h // s, w // s)  # x(1,256,40,40)


class Expand(nn.Module):
    """
    Expand模块 - 将通道扩展到宽高
    例如: x(1,64,80,80) -> x(1,16,160,160)
    """

    def __init__(self, gain=2):
        """
        Args:
            gain: 扩展倍数
        """
        super().__init__()
        self.gain = gain

    def forward(self, x):
        """前向传播"""
        b, c, h, w = x.size()
        s = self.gain
        x = x.view(b, s, s, c // s**2, h, w)  # x(1,2,2,16,80,80)
        x = x.permute(0, 3, 4, 1, 5, 2).contiguous()  # x(1,16,80,2,80,2)
        return x.view(b, c // s**2, h * s, w * s)  # x(1,16,160,160)


class Concat(nn.Module):
    """
    Concat模块 - 沿指定维度连接张量列表
    """

    def __init__(self, dimension=1):
        """
        Args:
            dimension: 连接的维度
        """
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """前向传播"""
        return torch.cat(x, self.d)


class Proto(nn.Module):
    """
    Proto模块 - YOLOv5分割模型的mask原型模块
    """

    def __init__(self, c1, c_=256, c2=32):
        """
        Args:
            c1: 输入通道数
            c_: 原型数量
            c2: mask数量
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """前向传播"""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class ImplicitA(nn.Module):
    """
    隐式加法模块
    """

    def __init__(self, channel, mean=0.0, std=0.02):
        """
        Args:
            channel: 通道数
            mean: 均值
            std: 标准差
        """
        super(ImplicitA, self).__init__()
        self.channel = channel
        self.mean = mean
        self.std = std
        self.implicit = nn.Parameter(torch.zeros(1, channel, 1, 1))
        nn.init.normal_(self.implicit, mean=self.mean, std=self.std)

    def forward(self, x):
        """前向传播"""
        return self.implicit + x


class ImplicitM(nn.Module):
    """
    隐式乘法模块
    """

    def __init__(self, channel, mean=1.0, std=0.02):
        """
        Args:
            channel: 通道数
            mean: 均值
            std: 标准差
        """
        super(ImplicitM, self).__init__()
        self.channel = channel
        self.mean = mean
        self.std = std
        self.implicit = nn.Parameter(torch.ones(1, channel, 1, 1))
        nn.init.normal_(self.implicit, mean=self.mean, std=self.std)

    def forward(self, x):
        """前向传播"""
        return self.implicit * x
