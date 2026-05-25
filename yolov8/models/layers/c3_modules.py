"""
C3和CSP模块

包含YOLOv5/v8中的C3系列和CSP(Cross Stage Partial)系列模块
这些是YOLO架构的核心组件,用于特征提取和融合

从common.py迁移而来
"""

import torch
import torch.nn as nn

try:
    from .conv import Conv
    from .bottleneck import Bottleneck
except ImportError:
    from yolov8.models.layers.conv import Conv
    from yolov8.models.layers.bottleneck import Bottleneck


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class C3TR(C3):
    """C3 module with TransformerBlock"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        try:
            from .transformer import TransformerBlock
        except ImportError:
            from yolov8.models.layers.transformer import TransformerBlock
        self.m = TransformerBlock(c_, c_, 4, n)


class C3SPP(C3):
    """C3 module with SPP"""
    def __init__(self, c1, c2, k=(5, 9, 13), n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        try:
            from .pooling import SPP
        except ImportError:
            from yolov8.models.layers.pooling import SPP
        self.m = SPP(c_, c_, k)


class C3Ghost(C3):
    """C3 module with GhostBottleneck"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        try:
            from .bottleneck import GhostBottleneck
        except ImportError:
            from yolov8.models.layers.bottleneck import GhostBottleneck
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions (YOLOv8)"""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class RepC3(nn.Module):
    """Rep C3 module"""
    def __init__(self, c1, c2, n=3, e=1.0):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(RepBottleneck(c2, c2) for _ in range(n)))
        self.cv3 = Conv(c2, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


# 为了RepC3,需要定义RepBottleneck(如果bottleneck.py中没有)
class RepBottleneck(nn.Module):
    """Rep Bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


# 导出所有C3和CSP模块
__all__ = [
    'C3',
    'C3x',
    'C3TR',
    'C3SPP',
    'C3Ghost',
    'C2f',
    'C2',
    'RepC3',
    'RepBottleneck',
]
