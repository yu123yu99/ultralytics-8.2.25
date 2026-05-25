#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块映射插件
用于标准化处理多版本模型兼容性所需的 Monkey Patching
"""

import sys
import importlib
from typing import Dict, Any, Optional
from yolov8.utils.plugin_manager import Plugin

class ModuleShimPlugin(Plugin):
    """
    负责动态模块映射的插件
    """
    def __init__(self, mapping: Optional[Dict[str, str]] = None):
        super().__init__(name="ModuleShimPlugin", version="1.0.0")
        self.mapping = mapping or {}
        self._original_modules = {}

    def initialize(self, manager: Any) -> bool:
        """
        进行模块映射注册
        """
        for old, new in self.mapping.items():
            try:
                if old in sys.modules:
                    self._original_modules[old] = sys.modules[old]
                
                # 动态导入新模块并映射
                sys.modules[old] = importlib.import_module(new)
                manager.logger.debug(f"[ModuleShim] Mapped {old} -> {new}")
            except Exception as e:
                manager.logger.error(f"[ModuleShim] Failed to map {old} -> {new}: {e}")
                return False
        return True

    def cleanup(self):
        """
        恢复原始模块
        """
        for old in self.mapping:
            if old in self._original_modules:
                sys.modules[old] = self._original_modules[old]
            elif old in sys.modules:
                del sys.modules[old]
