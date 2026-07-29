#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLM 语义缓存组件"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from threading import RLock
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

class ISemanticCacheDatabase(ABC):
    """语义缓存数据库接口"""
    
    @abstractmethod
    def query_semantic_cache(self, key: str) -> Optional[str]:
        """查询语义缓存"""
        pass
        
    @abstractmethod
    def upsert_semantic_cache(self, key: str, response: str) -> None:
        """保存语义缓存"""
        pass


class DefaultSemanticCacheDatabase(ISemanticCacheDatabase):
    """默认 SQLite 语义缓存适配器"""
    
    def __init__(self, db_manager_instance: Any = None):
        self._db = db_manager_instance
        
    def query_semantic_cache(self, key: str) -> Optional[str]:
        db = self._db
        if db is None:
            from yolov8.utils.database import db_manager
            db = db_manager
        return db.query_semantic_cache(key)
        
    def upsert_semantic_cache(self, key: str, response: str) -> None:
        db = self._db
        if db is None:
            from yolov8.utils.database import db_manager
            db = db_manager
        db.upsert_semantic_cache(key, response)


class SemanticCacheManager:
    """双级语义缓存管理器 (L1: Memory, L2: SQLite)"""
    
    def __init__(
        self,
        db_handler: Optional[ISemanticCacheDatabase] = None,
        max_entries: int = 200,
        logger: Optional[logging.Logger] = None
    ):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise ValueError("semantic cache max_entries must be a positive integer")
        if max_entries <= 0:
            raise ValueError("semantic cache max_entries must be a positive integer")
        self.logger = logger or logging.getLogger(__name__)
        self.db_handler = db_handler or DefaultSemanticCacheDatabase()
        self.max_entries = max_entries
        self.memory_cache: Dict[str, str] = OrderedDict()
        self._lock = RLock()

    def query(self, cache_key: str) -> Optional[str]:
        """双级缓存查询。"""
        cache_key = self._validate_cache_key(cache_key)
        # L1: 内存命中
        with self._lock:
            if cache_key in self.memory_cache:
                cached = self._coerce_cached_result(self.memory_cache[cache_key])
                if cached is not None:
                    self._mark_recent(cache_key)
                    return cached
                self.discard(cache_key)
            
        # L2: 数据库持久化命中
        try:
            db_res = self.db_handler.query_semantic_cache(cache_key)
            cached = self._coerce_cached_result(db_res)
            if cached is not None:
                with self._lock:
                    self.memory_cache[cache_key] = cached
                    self._mark_recent(cache_key)
                    self.trim()
                return cached
        except Exception as exc:
            self.logger.debug("VLM semantic cache lookup skipped: %s", exc, exc_info=True)
            
        return None

    def upsert(self, cache_key: str, result: str) -> None:
        """保存至内存与持久化数据库。"""
        cache_key = self._validate_cache_key(cache_key)
        normalized_result = self._coerce_cached_result(result)
        if normalized_result is None:
            raise ValueError("semantic cache result must be a non-empty string")
        with self._lock:
            self.memory_cache[cache_key] = normalized_result
            self._mark_recent(cache_key)
            self.trim()
        try:
            self.db_handler.upsert_semantic_cache(cache_key, normalized_result)
        except Exception as exc:
            self.logger.debug("VLM semantic cache persistence skipped: %s", exc, exc_info=True)

    def discard(self, cache_key: str) -> None:
        """放弃无效缓存键。"""
        with self._lock:
            try:
                self.memory_cache.pop(cache_key, None)
            except Exception as exc:
                self.logger.debug("VLM semantic cache discard skipped: %s", exc, exc_info=True)

    def trim(self) -> None:
        """基于最大项数的缓存裁剪。"""
        with self._lock:
            while len(self.memory_cache) > self.max_entries:
                try:
                    first_key = next(iter(self.memory_cache))
                except StopIteration:
                    break
                try:
                    self.memory_cache.pop(first_key, None)
                except Exception as exc:
                    self.logger.debug("VLM semantic cache trim skipped: %s", exc, exc_info=True)
                    break

    def _mark_recent(self, cache_key: str) -> None:
        move_to_end = getattr(self.memory_cache, "move_to_end", None)
        if callable(move_to_end):
            move_to_end(cache_key)

    @staticmethod
    def _validate_cache_key(cache_key: str) -> str:
        if not isinstance(cache_key, str) or not cache_key.strip():
            raise ValueError("semantic cache key must be a non-empty string")
        return cache_key.strip()

    @staticmethod
    def _coerce_cached_result(value: Any) -> Optional[str]:
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if not isinstance(value, str):
            return None
        value = value.strip()
        return value or None
