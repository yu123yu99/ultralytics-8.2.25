#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置缓存管理器
使用LRU缓存和过期机制提升配置读取性能
"""

import time
from typing import Any, Dict, Optional


class ConfigCache:
    """配置缓存管理器"""

    def __init__(self, ttl: int = 300):
        """
        Args:
            ttl: 缓存过期时间(秒),默认5分钟
        """
        self._cache: Dict[str, Any] = {}
        self._cache_time: Dict[str, float] = {}
        self._ttl = ttl
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        if key not in self._cache:
            self._misses += 1
            return None

        # 检查是否过期
        if time.time() - self._cache_time.get(key, 0) > self._ttl:
            self.invalidate(key)
            self._misses += 1
            return None

        self._hits += 1
        return self._cache[key]

    def set(self, key: str, value: Any):
        """设置缓存值"""
        self._cache[key] = value
        self._cache_time[key] = time.time()

    def invalidate(self, key: str):
        """使缓存失效"""
        self._cache.pop(key, None)
        self._cache_time.pop(key, None)

    def clear(self):
        """清空所有缓存"""
        self._cache.clear()
        self._cache_time.clear()
        self._hits = 0
        self._misses = 0

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0

        return {
            "total_keys": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "expired_keys": sum(1 for k in self._cache if time.time() - self._cache_time.get(k, 0) > self._ttl),
        }
