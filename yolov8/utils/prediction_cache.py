#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预测结果缓存模块（修复缺失文件）

用途：
- 为 core/predict.py 提供 create_prediction_cache()
- 为 tests/test_phase3_features.py 提供可运行的缓存实现
- 为 utils/enhanced_auto_recovery.py 提供 PredictionCache.clear_cache()

实现策略：
- 内存 LRU + TTL
- 可选磁盘持久化：尽量使用 pickle；如对象不可序列化则自动降级为仅内存
"""

from __future__ import annotations

import pickle
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from collections import OrderedDict

from yolov8.utils.common.hashing import (
    DEFAULT_SECURE_HASH,
    SECURE_HASH_ALGORITHMS,
    create_hasher,
)
from yolov8.utils.common.safe_pickle import safe_pickle_load
from yolov8.utils.common.standardized_logger import get_logger

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors
except ImportError:

    def handle_file_errors(func):
        return func


logger = get_logger(__name__)


@dataclass
class CacheEntry:
    value: Any
    created_at: float
    last_access: float


class PredictionCache:
    """预测结果缓存（LRU + TTL）"""

    def __init__(
        self,
        max_size: int = 1000,
        ttl: float = 3600.0,
        cache_dir: str = "cache/predictions",
        hash_method: str = DEFAULT_SECURE_HASH,
        logger=None,
        enable_disk: bool = True,
    ):
        self.logger = logger or get_logger(__name__)
        self.max_size = int(max_size)
        self.ttl = float(ttl)
        self.cache_dir = Path(cache_dir)
        requested_hash_method = str(hash_method or "").strip().lower()
        if requested_hash_method not in SECURE_HASH_ALGORITHMS:
            self.logger.warning(
                "预测缓存哈希算法 %r 不安全或不受支持，已回退为 %s",
                requested_hash_method,
                DEFAULT_SECURE_HASH,
            )
            requested_hash_method = DEFAULT_SECURE_HASH
        self.hash_method = requested_hash_method
        self.enable_disk = bool(enable_disk)

        self._store: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

        if self.enable_disk:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self.logger.warning(f"创建缓存目录失败，降级为仅内存: {e}")
                self.enable_disk = False

    def _make_key(self, source: str, **params: Any) -> str:
        """
        生成缓存键。

        重要：必须把会影响推理结果的关键参数纳入 key，避免缓存串台。
        例如：model_path/device/imgsz/conf/iou 等。
        """
        # 固定顺序序列化，避免 dict 顺序导致键不稳定
        parts = [f"source={source}"]
        for k in sorted(params.keys()):
            parts.append(f"{k}={params[k]}")
        raw = "|".join(parts)
        # 使用内置hash函数进行快速哈希（仅用于内存缓存键）
        if not hasattr(self, "_key_cache"):
            self._key_cache = {}
        if raw not in self._key_cache:
            h = create_hasher(self.hash_method)
            h.update(raw.encode("utf-8"))
            self._key_cache[raw] = h.hexdigest()
            # 限制缓存大小，避免内存泄漏
            if len(self._key_cache) > 10000:
                # 保留最近使用的50%
                items = list(self._key_cache.items())
                self._key_cache = dict(items[-5000:])
        return self._key_cache[raw]

    def _is_expired(self, entry: CacheEntry) -> bool:
        return (time.time() - entry.created_at) > self.ttl

    def _disk_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    @handle_file_errors
    def get(self, source: str, conf: Optional[float] = None, iou: Optional[float] = None, **kwargs: Any) -> Any:
        key = self._make_key(source, conf=conf, iou=iou, **kwargs)

        # 1) 内存命中
        if key in self._store:
            entry = self._store[key]
            if self._is_expired(entry):
                del self._store[key]
            else:
                entry.last_access = time.time()
                self._store.move_to_end(key)
                self._hits += 1
                return entry.value

        # 2) 磁盘命中（可选）
        if self.enable_disk:
            p = self._disk_path(key)
            if p.exists():
                try:
                    with open(p, "rb") as f:
                        value = safe_pickle_load(f)
                    self._set_memory(key, value)
                    self._hits += 1
                    return value
                except Exception as e:
                    # 磁盘内容损坏/不可读，直接删除
                    self.logger.debug(f"读取缓存失败，将删除: {p} ({e})")
                    try:
                        p.unlink(missing_ok=True)  # py3.8+ ok
                    except Exception as exc:
                        self.logger.debug("删除损坏缓存文件失败: %s (%s)", p, exc, exc_info=True)
        self._misses += 1
        return None

    def _set_memory(self, key: str, value: Any):
        now = time.time()
        self._store[key] = CacheEntry(value=value, created_at=now, last_access=now)
        self._store.move_to_end(key)

        while len(self._store) > self.max_size:
            old_key, _ = self._store.popitem(last=False)
            self._evictions += 1
            if self.enable_disk:
                try:
                    self._disk_path(old_key).unlink(missing_ok=True)
                except Exception as exc:
                    self.logger.debug("删除被淘汰的磁盘缓存失败: %s (%s)", old_key, exc, exc_info=True)
    @handle_file_errors
    def set(
        self, source: str, value: Any, conf: Optional[float] = None, iou: Optional[float] = None, **kwargs: Any
    ) -> bool:
        key = self._make_key(source, conf=conf, iou=iou, **kwargs)
        self._set_memory(key, value)

        if self.enable_disk:
            p = self._disk_path(key)
            try:
                with open(p, "wb") as f:
                    pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as e:
                # 如果对象不可序列化，保持内存缓存即可
                self.logger.debug(f"缓存对象不可持久化，已降级为仅内存: {e}")
                try:
                    p.unlink(missing_ok=True)
                except Exception as exc:
                    self.logger.debug("删除不可持久化缓存文件失败: %s (%s)", p, exc, exc_info=True)
        return True

    @handle_file_errors
    def clear(self):
        """清空缓存（测试用）"""
        self._store.clear()
        if self.enable_disk:
            try:
                for f in self.cache_dir.glob("*.pkl"):
                    try:
                        f.unlink()
                    except Exception as exc:
                        self.logger.debug("清理缓存文件失败: %s (%s)", f, exc, exc_info=True)
            except Exception as exc:
                self.logger.debug("遍历缓存目录失败: %s (%s)", self.cache_dir, exc, exc_info=True)
    def clear_cache(self):
        """兼容 enhanced_auto_recovery.py 的旧调用名"""
        self.clear()

    def get_statistics(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100.0) if total else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "total_size": len(self._store),
            "evictions": self._evictions,
            "disk_enabled": self.enable_disk,
            "cache_dir": str(self.cache_dir),
        }


def create_prediction_cache(
    max_size: int = 1000,
    ttl: float = 3600.0,
    cache_dir: str = "cache/predictions",
    hash_method: str = DEFAULT_SECURE_HASH,
    logger: Optional[logging.Logger] = None,
) -> PredictionCache:
    return PredictionCache(
        max_size=max_size,
        ttl=ttl,
        cache_dir=cache_dir,
        hash_method=hash_method,
        logger=logger,
    )


__all__ = ["PredictionCache", "create_prediction_cache"]
