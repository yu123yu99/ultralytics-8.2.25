#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8.utils.common — 公共工具子包

主要公开接口：
  - CacheManager: 统一缓存门面 (MemoryCache / DiskCache / TieredCache / CacheFactory)
  - IntelligentCache: 支持 LRU/LFU/Adaptive 的智能缓存（来自 cache_optimizer）
  - EventBus: 轻量级进程内事件总线
  - TaskQueue / TaskScheduler: 任务队列与调度器
"""

from .cache_manager import (
    BaseCache,
    CacheFactory,
    DiskCache,
    MemoryCache,
    TieredCache,
    get_prediction_cache,
    get_vlm_cache,
)
from .cache_optimizer import IntelligentCache, create_intelligent_cache
from .event_bus import EventBus
from .logger import get_logger
from .retry import retry, RetryConfig

__all__ = [
    # 缓存管理
    "BaseCache",
    "MemoryCache",
    "DiskCache",
    "TieredCache",
    "CacheFactory",
    "get_vlm_cache",
    "get_prediction_cache",
    "IntelligentCache",
    "create_intelligent_cache",
    # 事件总线
    "EventBus",
    # 日志
    "get_logger",
    # 重试
    "retry",
    "RetryConfig",
]
