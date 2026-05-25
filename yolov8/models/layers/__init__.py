"""
模型层模块
包含各种神经网络层的实现
"""

from .conv import (
    autopad,
    Conv,
    DWConv,
    DWConvTranspose2d,
    GhostConv,
    CrossConv,
)

from .transformer import (
    TransformerLayer,
    TransformerBlock,
)

from .bottleneck import (
    Bottleneck,
    BottleneckCSP,
    GhostBottleneck,
)

from .pooling import (
    SPP,
    SPPF,
)

from .misc import (
    Focus,
    Contract,
    Expand,
    Concat,
    Proto,
    ImplicitA,
    ImplicitM,
)

from .attention_modules import (
    SELayer,
    ChannelAttention,
    SpatialAttention,
    CBAM,
    ECALayer,
    CoordAtt,
)

from .c3_modules import (
    C3,
    C3x,
    C3TR,
    C3SPP,
    C3Ghost,
    C2f,
    C2,
    RepC3,
)

from .advanced_modules import (
    RepConv,
    ConvBN,
    WindowAttention,
    SwinTransformerLayer,
    DropPath,
    Mlp,
    SEBlock,
    MixConv2d,
    Ensemble,
)

__all__ = [
    # 卷积层
    "autopad",
    "Conv",
    "DWConv",
    "DWConvTranspose2d",
    "GhostConv",
    "CrossConv",
    # Transformer
    "TransformerLayer",
    "TransformerBlock",
    # Bottleneck
    "Bottleneck",
    "BottleneckCSP",
    "GhostBottleneck",
    # Pooling
    "SPP",
    "SPPF",
    # 其他基础模块
    "Focus",
    "Contract",
    "Expand",
    "Concat",
    "Proto",
    "ImplicitA",
    "ImplicitM",
    # 注意力机制
    "SELayer",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "ECALayer",
    "CoordAtt",
    # C3和CSP模块
    "C3",
    "C3x",
    "C3TR",
    "C3SPP",
    "C3Ghost",
    "C2f",
    "C2",
    "RepC3",
    # 高级模块
    "RepConv",
    "ConvBN",
    "WindowAttention",
    "SwinTransformerLayer",
    "DropPath",
    "Mlp",
    "SEBlock",
    "MixConv2d",
    "Ensemble",
]
