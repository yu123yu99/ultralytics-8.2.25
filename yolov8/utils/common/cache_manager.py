#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一缓存管理器 (cache_manager.py)
由数据管道智能体维护 — 严禁引入模型推理或训练逻辑

职责：
  - 为 VLM 多模态请求和图像预测结果提供统一的缓存门面 (Facade)
  - 提供 MemoryCache（内存 LRU + TTL）和 DiskCache（磁盘持久化）两种实现
  - CacheFactory 根据配置自动选择合适的缓存后端
  - 桥接已有的 IntelligentCache（cache_optimizer.py）与 PredictionCache（prediction_cache.py）

所有路径和参数均从 ConfigManager 读取，禁止硬编码。
"""

from __future__ import annotations

import logging
import pickle
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

from yolov8.utils.common.hashing import hash_text
from yolov8.utils.common.safe_pickle import safe_pickle_load

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置辅助
# ---------------------------------------------------------------------------

try:
    from yolov8.utils.config import config as _global_cfg
except ImportError:
    _global_cfg = None


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 抽象接口
# ---------------------------------------------------------------------------

class BaseCache(ABC):
    """所有缓存后端的公共抽象接口。"""

    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """获取缓存值；未命中或已过期返回 None。"""

    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> bool:
        """写入缓存。ttl 为 None 时使用实例默认 TTL。"""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """删除指定键；返回是否实际存在并删除。"""

    @abstractmethod
    def clear(self) -> None:
        """清空全部缓存。"""

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """返回统计信息字典。"""


# ---------------------------------------------------------------------------
# 内存缓存（LRU + TTL）
# ---------------------------------------------------------------------------

class MemoryCache(BaseCache):
    """
    基于 OrderedDict 的线程安全内存 LRU + TTL 缓存。

    适合缓存：
      - 高频短生命周期的检测结果（BBox 列表）
      - VLM 请求的文本响应摘要

    示例::

        cache = MemoryCache(max_size=500, default_ttl=300)
        cache.set("key1", {"boxes": [...]})
        result = cache.get("key1")
    """

    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: float = 3600.0,
        logger_inst: Optional[logging.Logger] = None,
    ) -> None:
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._logger = logger_inst or logging.getLogger(__name__)

    # ---------- 公开 API ----------

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._store:
                self._misses += 1
                return None
            entry = self._store[key]
            if time.time() > entry["expire_at"]:
                del self._store[key]
                self._misses += 1
                return None
            # LRU：命中后移至末尾
            self._store.move_to_end(key)
            self._hits += 1
            return entry["value"]

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> bool:
        effective_ttl = ttl if ttl is not None else self._default_ttl
        expire_at = time.time() + effective_ttl
        with self._lock:
            if key in self._store:
                self._store[key]["value"] = value
                self._store[key]["expire_at"] = expire_at
                self._store.move_to_end(key)
                return True
            # 淘汰最久未使用的条目
            while len(self._store) >= self._max_size:
                evicted_key, _ = self._store.popitem(last=False)
                self._evictions += 1
                self._logger.debug(f"[MemoryCache] LRU 淘汰: {evicted_key}")
            self._store[key] = {"value": value, "expire_at": expire_at}
            return True

    def delete(self, key: str) -> bool:
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._logger.info("[MemoryCache] 缓存已清空")

    def get_stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        return {
            "backend": "memory",
            "size": len(self._store),
            "max_size": self._max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate_pct": round(self._hits / total * 100, 2) if total else 0.0,
            "evictions": self._evictions,
        }


# ---------------------------------------------------------------------------
# 磁盘缓存（文件系统 + Pickle）
# ---------------------------------------------------------------------------

class DiskCache(BaseCache):
    """
    基于文件系统的磁盘持久化缓存。

    适合缓存：
      - VLM 的大体积文本/图片响应（避免内存膨胀）
      - 需要在程序重启后依然有效的推理结果

    缓存文件格式：{cache_dir}/{md5(key)}.pkl，元过期时间内嵌于 pickle 中。
    磁盘缓存文件损坏时自动删除并返回 None，不影响正常流程。

    示例::

        cache = DiskCache(cache_dir=".cache/vlm", default_ttl=86400)
        cache.set("req_hash_abc", large_response_dict)
        result = cache.get("req_hash_abc")
    """

    def __init__(
        self,
        cache_dir: str = ".cache/disk",
        default_ttl: float = 86400.0,
        logger_inst: Optional[logging.Logger] = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._default_ttl = default_ttl
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._logger = logger_inst or logging.getLogger(__name__)
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._logger.warning(f"[DiskCache] 创建缓存目录失败: {exc}")

    # ---------- 内部工具 ----------

    def _path_for(self, key: str) -> Path:
        h = hash_text(key)
        return self._cache_dir / f"{h}.pkl"

    def _remove_file(self, path: Path, *, reason: str) -> bool:
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError as exc:
            self._logger.warning(
                "[DiskCache] Failed to remove %s while %s: %s", path, reason, exc
            )
            return False

    # ---------- 公开 API ----------

    def get(self, key: str) -> Optional[Any]:
        p = self._path_for(key)
        if not p.exists():
            self._misses += 1
            return None
        try:
            with self._lock:
                with open(p, "rb") as f:
                    payload = safe_pickle_load(f)
            if time.time() > payload["expire_at"]:
                p.unlink(missing_ok=True)
                self._misses += 1
                return None
            self._hits += 1
            return payload["value"]
        except Exception as exc:
            self._logger.debug(f"[DiskCache] 读取失败，删除损坏文件 {p}: {exc}")
            self._remove_file(p, reason="discarding an unreadable cache entry")
            self._misses += 1
            return None

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> bool:
        effective_ttl = ttl if ttl is not None else self._default_ttl
        payload = {"value": value, "expire_at": time.time() + effective_ttl}
        p = self._path_for(key)
        try:
            with self._lock:
                with open(p, "wb") as f:
                    pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            return True
        except Exception as exc:
            self._logger.debug(f"[DiskCache] 写入失败（对象不可序列化？）: {exc}")
            self._remove_file(p, reason="rolling back a failed cache write")
            return False

    def delete(self, key: str) -> bool:
        p = self._path_for(key)
        if p.exists():
            return self._remove_file(p, reason="deleting a cache entry")
        return False

    def clear(self) -> None:
        failures = 0
        with self._lock:
            for f in self._cache_dir.glob("*.pkl"):
                if not self._remove_file(f, reason="clearing the cache"):
                    failures += 1
        if failures:
            self._logger.warning("[DiskCache] Cache clear completed with %s failure(s)", failures)
        else:
            self._logger.info("[DiskCache] 磁盘缓存已清空")

    def evict_expired(self) -> int:
        """主动清理已过期的缓存文件，返回清理数量。"""
        count = 0
        now = time.time()
        for f in list(self._cache_dir.glob("*.pkl")):
            try:
                with open(f, "rb") as fp:
                    payload = safe_pickle_load(fp)
                if now > payload.get("expire_at", 0):
                    f.unlink(missing_ok=True)
                    count += 1
            except Exception:
                if self._remove_file(f, reason="discarding an invalid cache entry"):
                    count += 1
        self._logger.info(f"[DiskCache] 清理过期文件: {count} 个")
        return count

    def get_stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        file_count = len(list(self._cache_dir.glob("*.pkl")))
        return {
            "backend": "disk",
            "cache_dir": str(self._cache_dir),
            "file_count": file_count,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate_pct": round(self._hits / total * 100, 2) if total else 0.0,
        }


# ---------------------------------------------------------------------------
# 层叠缓存（内存 L1 + 磁盘 L2）
# ---------------------------------------------------------------------------

class TieredCache(BaseCache):
    """
    两级层叠缓存：先查 L1 内存，再查 L2 磁盘，同时回写。
    兼顾速度（内存）和持久（磁盘）两个目标。
    """

    def __init__(self, l1: MemoryCache, l2: DiskCache) -> None:
        self._l1 = l1
        self._l2 = l2

    def get(self, key: str) -> Optional[Any]:
        val = self._l1.get(key)
        if val is not None:
            return val
        val = self._l2.get(key)
        if val is not None:
            # L2 命中，回写进 L1 热缓存
            self._l1.set(key, val)
        return val

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> bool:
        self._l1.set(key, value, ttl)
        return self._l2.set(key, value, ttl)

    def delete(self, key: str) -> bool:
        r1 = self._l1.delete(key)
        r2 = self._l2.delete(key)
        return r1 or r2

    def clear(self) -> None:
        self._l1.clear()
        self._l2.clear()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "backend": "tiered",
            "l1": self._l1.get_stats(),
            "l2": self._l2.get_stats(),
        }


# ---------------------------------------------------------------------------
# CacheFactory — 根据配置自动创建合适的缓存
# ---------------------------------------------------------------------------

class CacheFactory:
    """
    根据 ConfigManager 配置自动创建缓存实例的工厂类。

    配置键映射（均来自 config.yaml）：
      - prediction.enable_cache    → 是否为预测结果启用缓存
      - prediction.cache_ttl       → 预测缓存 TTL（秒）
      - vlm.enable_cache           → 是否为 VLM 请求启用缓存
      - vlm.cache_dir              → VLM 磁盘缓存目录
      - inference.enable_cache     → 是否为推理启用缓存
      - inference.cache_ttl_sec    → 推理缓存 TTL

    示例::

        from yolov8.utils.common.cache_manager import CacheFactory
        factory = CacheFactory()
        vlm_cache = factory.create_vlm_cache()
        pred_cache = factory.create_prediction_cache()
    """

    def __init__(self, cfg: Optional[Any] = None) -> None:
        self._cfg = cfg or _global_cfg

    def create_vlm_cache(self) -> BaseCache:
        """创建用于 VLM 请求缓存的两级层叠缓存。"""
        enabled: bool = _cfg_get(self._cfg, "vlm.enable_cache", default=True)
        if not enabled:
            logger.info("[CacheFactory] VLM 缓存已禁用，返回 NullCache")
            return _NullCache()

        cache_dir: str = _cfg_get(self._cfg, "vlm.cache_dir", default=".cache/vlm")
        ttl: float = float(_cfg_get(self._cfg, "vlm.timeout_seconds", default=3600) * 24)

        l1 = MemoryCache(max_size=200, default_ttl=ttl)
        l2 = DiskCache(cache_dir=cache_dir, default_ttl=ttl)
        logger.info(f"[CacheFactory] 已创建 VLM 两级缓存: dir={cache_dir}, ttl={ttl}s")
        return TieredCache(l1, l2)

    def create_prediction_cache(self) -> BaseCache:
        """创建用于模型预测结果缓存的纯内存缓存。"""
        enabled: bool = _cfg_get(self._cfg, "prediction.enable_cache", default=True)
        if not enabled:
            logger.info("[CacheFactory] 预测缓存已禁用，返回 NullCache")
            return _NullCache()

        ttl: float = float(_cfg_get(self._cfg, "prediction.cache_ttl", default=3600))
        cache = MemoryCache(max_size=1000, default_ttl=ttl)
        logger.info(f"[CacheFactory] 已创建预测结果内存缓存: ttl={ttl}s")
        return cache

    def create_inference_cache(self) -> BaseCache:
        """创建用于推理缓存的内存缓存（配置来自 inference 节点）。"""
        enabled: bool = _cfg_get(self._cfg, "inference.enable_cache", default=True)
        if not enabled:
            return _NullCache()

        ttl: float = float(_cfg_get(self._cfg, "inference.cache_ttl_sec", default=300))
        return MemoryCache(max_size=500, default_ttl=ttl)


# ---------------------------------------------------------------------------
# NullCache — 透明的无操作缓存（用于禁用场景）
# ---------------------------------------------------------------------------

class _NullCache(BaseCache):
    """透明的无操作缓存，禁用缓存时使用，避免调用方判断 None。"""

    def get(self, key: str) -> Optional[Any]:
        return None

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> bool:
        return True

    def delete(self, key: str) -> bool:
        return False

    def clear(self) -> None:
        return None

    def get_stats(self) -> Dict[str, Any]:
        return {"backend": "null", "enabled": False}


# ---------------------------------------------------------------------------
# 模块级快捷函数
# ---------------------------------------------------------------------------

def get_vlm_cache(cfg: Optional[Any] = None) -> BaseCache:
    """快速获取 VLM 全局缓存实例。"""
    return CacheFactory(cfg).create_vlm_cache()


def get_prediction_cache(cfg: Optional[Any] = None) -> BaseCache:
    """快速获取预测结果全局缓存实例。"""
    return CacheFactory(cfg).create_prediction_cache()


__all__ = [
    "BaseCache",
    "MemoryCache",
    "DiskCache",
    "TieredCache",
    "CacheFactory",
    "get_vlm_cache",
    "get_prediction_cache",
]
