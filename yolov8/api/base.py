#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
插件系统基类与 SDK 接口定义
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

class BasePlugin(ABC):
    """插件基类"""
    
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.enabled = False

    @abstractmethod
    def on_load(self):
        """插件加载时调用"""
        pass

    def on_enable(self):
        """插件启用时调用"""
        self.enabled = True

    def on_disable(self):
        """插件禁用时调用"""
        self.enabled = False

class DetectionHook(BasePlugin):
    """检测管线钩子插件"""
    
    def pre_process(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        前处理 Hook
        Args:
            bgr_image: 原始图像 (OpenCV 格式)
        Returns:
            处理后的图像
        """
        return bgr_image

    def post_process(self, results: Any) -> Any:
        """
        后处理 Hook
        Args:
            results: YOLO 检测结果对象
        Returns:
            过滤或增强后的结果
        """
        return results

class UIPlugin(BasePlugin):
    """UI 扩展插件"""
    
    def on_ui_init(self, main_window: Any):
        """
        UI 初始化 Hook
        Args:
            main_window: QMainWindow 实例
        """
        del main_window
        return None
