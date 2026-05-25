#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缓存优化模块
智能缓存管理，提升性能
"""

import time
import hashlib
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
from collections import OrderedDict
import threading


@dataclass
class CacheEntry:
    """缓存条目"""

    key: str
    value: Any
    access_time: float
    access_count: int = 0
    size: int = 0


class IntelligentCache:
    """
    智能缓存管理器
    支持LRU、LFU、自适应策略
    """

    def __init__(
        self, max_size: int = 1000, ttl: float = 3600.0, strategy: str = "lru", logger: Optional[logging.Logger] = None
    ):
        """
        初始化智能缓存

        Args:
            max_size: 最大缓存条目数
            ttl: 生存时间（秒）
            strategy: 缓存策略 ('lru', 'lfu', 'adaptive')
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.max_size = max_size
        self.ttl = ttl
        self.strategy = strategy

        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.lock = threading.Lock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        with self.lock:
            if key not in self.cache:
                self._misses += 1
                return None

            entry = self.cache[key]

            # 检查是否过期
            if time.time() - entry.access_time > self.ttl:
                del self.cache[key]
                self._misses += 1
                return None

            # 更新访问信息
            entry.access_time = time.time()
            entry.access_count += 1

            # 移动到末尾（LRU）
            if self.strategy == "lru":
                self.cache.move_to_end(key)

            self._hits += 1
            return entry.value

    def set(self, key: str, value: Any, size: int = 0):
        """设置缓存值"""
        with self.lock:
            # 如果已存在，更新
            if key in self.cache:
                entry = self.cache[key]
                entry.value = value
                entry.access_time = time.time()
                entry.size = size
                if self.strategy == "lru":
                    self.cache.move_to_end(key)
                return

            # 如果缓存已满，移除条目
            while len(self.cache) >= self.max_size:
                self._evict_entry()

            # 添加新条目
            entry = CacheEntry(key=key, value=value, access_time=time.time(), size=size)
            self.cache[key] = entry

            if self.strategy == "lru":
                self.cache.move_to_end(key)

    def _evict_entry(self):
        """移除缓存条目"""
        if not self.cache:
            return

        if self.strategy == "lru":
            # 移除最久未使用的
            self.cache.popitem(last=False)
        elif self.strategy == "lfu":
            # 移除访问次数最少的
            least_frequent = min(self.cache.items(), key=lambda x: x[1].access_count)
            del self.cache[least_frequent[0]]
        else:  # adaptive
            # 自适应策略：综合考虑访问时间和频率
            now = time.time()
            scores = {k: (now - v.access_time) / max(v.access_count, 1) for k, v in self.cache.items()}
            worst_key = max(scores.items(), key=lambda x: x[1])[0]
            del self.cache[worst_key]

        self._evictions += 1

    def clear(self):
        """清空缓存"""
        with self.lock:
            self.cache.clear()

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        total_requests = self._hits + self._misses
        hit_rate = self._hits / max(total_requests, 1)

        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "evictions": self._evictions,
            "strategy": self.strategy,
        }


def create_intelligent_cache(
    max_size: int = 1000, ttl: float = 3600.0, strategy: str = "lru", logger: Optional[logging.Logger] = None
) -> IntelligentCache:
    """创建智能缓存实例"""
    return IntelligentCache(max_size=max_size, ttl=ttl, strategy=strategy, logger=logger)
