#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能缓存模块（兼容层）

GUI 与部分工具期望存在 utils/intelligent_cache.py。
实际实现已在 utils/cache_optimizer.py 中提供 IntelligentCache。
此文件仅做向后兼容的导出。
"""

from yolov8.utils.common.cache_optimizer import IntelligentCache, create_intelligent_cache

__all__ = ["IntelligentCache", "create_intelligent_cache"]
