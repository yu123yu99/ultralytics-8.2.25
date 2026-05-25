#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
format_utils 兼容层
将 yolov8.utils.common.format_utils 重新导出，以支持旧的导入路径
"""

from yolov8.utils.common.format_utils import *

try:
    from yolov8.utils.common.format_utils import format_duration
except ImportError:
    def format_duration(seconds: float) -> str:
        """格式化时间为人类可读格式"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"
