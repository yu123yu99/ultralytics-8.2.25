"""
YOLOv9特定模块

包含YOLOv9专用的网络层和组件
从common.py迁移而来
"""

import torch
import torch.nn as nn

# 从layers导入基础组件
try:
    from ..layers.conv import Conv
    from ..layers.pooling import SPP
except ImportError:
    from yolov8.models.layers.conv import Conv
    from yolov8.models.layers.pooling import SPP


# ==================== YOLOv9特定模块 ====================

class ADown(nn.Module):
    """YOLOv9 ADown module for downsampling"""
    def __init__(self, c1, c2):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """YOLOv9 SPP-ELAN module"""
    def __init__(self, c1, c2, c3, k=5):
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class RepNCSPELAN4(nn.Module):
    """YOLOv9 RepNCSPELAN4 module"""
    def __init__(self, c1, c2, c3, c4, c5=1):
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x):
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class RepNCSP(nn.Module):
    """YOLOv9 RepNCSP module"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through RepNCSP layer."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class RepBottleneck(nn.Module):
    """YOLOv9 RepBottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass through RepBottleneck."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class CBLinear(nn.Module):
    """YOLOv9 CBLinear module"""
    def __init__(self, c1, c2s, k=1, s=1, p=None, g=1):
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, p if p is not None else k // 2, groups=g, bias=True)

    def forward(self, x):
        """Forward pass through CBLinear."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """YOLOv9 CBFuse module"""
    def __init__(self, idx):
        super().__init__()
        self.idx = idx

    def forward(self, xs):
        """Forward pass through CBFuse."""
        target_size = xs[-1].shape[2:]
        res = [torch.nn.functional.interpolate(x[self.idx[i]], size=target_size, mode='nearest') 
               for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class Silence(nn.Module):
    """YOLOv9 Silence module - passes input through unchanged"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """Forward pass - returns input unchanged."""
        return x


# ==================== 导出列表 ====================

__all__ = [
    'ADown',
    'SPPELAN',
    'RepNCSPELAN4',
    'RepNCSP',
    'RepBottleneck',
    'CBLinear',
    'CBFuse',
    'Silence',
]
