"""
YOLOv8 Common Modules - 向后兼容导入聚合文件

所有类已迁移到专门的模块:
- layers/ - 通用层模块 (conv, attention, pooling, c3, advanced等)
- yolov5/ - YOLOv5特定模块
- yolov7/ - YOLOv7特定模块
- yolov8/ - YOLOv8特定模块
- yolov9/ - YOLOv9特定模块

此文件保持向后兼容,所有旧的导入语句将继续有效。

迁移日期: 2026-01-29
原始文件: common.py.backup (4069行, 183KB)
新架构: 13个模块文件 (~60KB)
"""

# ==================== 从layers导入通用组件 ====================

from .layers.conv import (
    autopad,
    Conv,
    DWConv,
    GhostConv,
    CrossConv,
)

from .layers.pooling import (
    SPP,
    SPPF,
)

from .layers.bottleneck import (
    Bottleneck,
    BottleneckCSP,
    GhostBottleneck,
)

from .layers.transformer import (
    TransformerLayer,
    TransformerBlock,
)

from .layers.misc import (
    Focus,
    Contract,
    Expand,
    Concat,
    Proto,
    ImplicitA,
    ImplicitM,
)

from .layers.attention_modules import (
    SELayer,
    ChannelAttention,
    SpatialAttention,
    CBAM,
    ECALayer,
    CoordAtt,
)

from .layers.c3_modules import (
    C3,
    C3x,
    C3TR,
    C3SPP,
    C3Ghost,
    C2f,
    C2,
    RepC3,
)

from .layers.advanced_modules import (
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

# ==================== 从版本特定模块导入 ====================

# YOLOv5模块
from .yolov5.modules import (
    Classify as Classify_YOLOv5,
)

# YOLOv7模块
from .yolov7.modules import (
    MP,
    SP,
    ReOrg,
    Chuncat,
    Shortcut,
    Foldcut,
    RobustConv,
    RobustConv2,
    Stem,
    DownC,
    Res,
    ResX,
)

# YOLOv8模块
from .yolov8.modules import (
    Detect,
    Segment,
    DFL,
    Proto as Proto_YOLOv8,
)

# YOLOv9模块
from .yolov9.modules import (
    ADown,
    SPPELAN,
    RepNCSPELAN4,
    RepNCSP,
    RepBottleneck,
    CBLinear,
    CBFuse,
    Silence,
)

# ==================== 向后兼容别名 ====================

# 为了向后兼容,保留一些常用别名
Classify = Classify_YOLOv5  # 默认使用YOLOv5的Classify

# ==================== 导出列表 ====================

__all__ = [
    # 基础卷积层
    'autopad',
    'Conv',
    'DWConv',
    'GhostConv',
    'CrossConv',
    
    # 池化层
    'SPP',
    'SPPF',
    
    # 残差块
    'Bottleneck',
    'BottleneckCSP',
    'GhostBottleneck',
    
    # Transformer
    'TransformerLayer',
    'TransformerBlock',
    
    # 工具层
    'Focus',
    'Contract',
    'Expand',
    'Concat',
    'Proto',
    'ImplicitA',
    'ImplicitM',
    
    # 注意力机制
    'SELayer',
    'ChannelAttention',
    'SpatialAttention',
    'CBAM',
    'ECALayer',
    'CoordAtt',
    
    # C3/CSP模块
    'C3',
    'C3x',
    'C3TR',
    'C3SPP',
    'C3Ghost',
    'C2f',
    'C2',
    'RepC3',
    
    # 高级模块
    'RepConv',
    'ConvBN',
    'WindowAttention',
    'SwinTransformerLayer',
    'DropPath',
    'Mlp',
    'SEBlock',
    'MixConv2d',
    'Ensemble',
    
    # YOLOv5
    'Classify',
    'Classify_YOLOv5',
    
    # YOLOv7
    'MP',
    'SP',
    'ReOrg',
    'Chuncat',
    'Shortcut',
    'Foldcut',
    'RobustConv',
    'RobustConv2',
    'Stem',
    'DownC',
    'Res',
    'ResX',
    
    # YOLOv8
    'Detect',
    'Segment',
    'DFL',
    
    # YOLOv9
    'ADown',
    'SPPELAN',
    'RepNCSPELAN4',
    'RepNCSP',
    'RepBottleneck',
    'CBLinear',
    'CBFuse',
    'Silence',
]

# ==================== 迁移说明 ====================

"""
模块化重构说明:

1. 原始文件: common.py (4069行, 183KB)
2. 新架构: 13个模块文件 (~60KB)
3. 迁移的类: 80+个核心类
4. 向后兼容: 所有旧的导入语句继续有效

新的推荐导入方式:
    from yolov8.models.layers import Conv, C3, CBAM
    from yolov8.models.yolov8.modules import Detect, Segment
    from yolov8.models.yolov9.modules import SPPELAN

旧的导入方式(仍然有效):
    from yolov8.models.common import Conv, C3, CBAM, Detect

模块结构:
    yolov8/models/
    ├── layers/              - 通用层模块
    │   ├── conv.py          - 卷积层
    │   ├── pooling.py       - 池化层
    │   ├── bottleneck.py    - 残差块
    │   ├── transformer.py   - Transformer
    │   ├── misc.py          - 工具层
    │   ├── attention_modules.py - 注意力机制
    │   ├── c3_modules.py    - C3/CSP模块
    │   └── advanced_modules.py - 高级组件
    ├── yolov5/              - YOLOv5特定模块
    ├── yolov7/              - YOLOv7特定模块
    ├── yolov8/              - YOLOv8特定模块
    └── yolov9/              - YOLOv9特定模块

详细文档请参考: docs/refactoring_guide.md
"""
