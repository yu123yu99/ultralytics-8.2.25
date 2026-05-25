#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库管理器 (Database Manager)
使用 SQLite 实现轻量级数据持久化。
"""

import sqlite3
import threading
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)

class DatabaseManager:
    """线程安全的 SQLite 封装"""
    
    def __init__(self, db_path: str = "data/system.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self):
        """初始化表结构 (🔴 增强：开启 WAL 模式)"""
        with self._lock:
            try:
                conn = self._get_conn()
                # 开启 WAL 模式：实现读写不互斥，大幅提升 GUI 环境下的数据库性能
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;") # 提升写入性能的同时保证安全性
                
                cursor = conn.cursor()
                
                # 实体轨迹表
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS entities (
                        id TEXT PRIMARY KEY,
                        label TEXT,
                        first_seen REAL,
                        last_seen REAL,
                        attributes TEXT -- JSON
                    )
                ''')
                
                # 足迹表 (存储时间序列)
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS footprints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        entity_id TEXT,
                        timestamp REAL,
                        camera_id TEXT,
                        x REAL,
                        y REAL,
                        FOREIGN KEY(entity_id) REFERENCES entities(id)
                    )
                ''')
                
                # 审计日志表
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        topic TEXT,
                        payload TEXT -- JSON
                    )
                ''')

                # 🔴 实施 5：新增性能指标表 (支持 7x24h 追踪)
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS performance_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        operation TEXT,
                        duration_ms REAL,
                        memory_mb REAL,
                        cpu_percent REAL,
                        extra_data TEXT -- JSON
                    )
                ''')

                # 🔴 补丁 1.1：语义缓存持久化表
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS vlm_semantic_cache (
                        cache_key TEXT PRIMARY KEY,
                        response TEXT,
                        timestamp TEXT
                    )
                ''')
                
                conn.commit()
                conn.close()
                logger.info(f"Database initialized: {self.db_path}")
            except Exception as e:
                logger.error(f"Database init failed: {e}")

    def insert_entity(self, entity_id: str, label: str, timestamp: float):
        """插入或更新实体"""
        with self._lock:
            try:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO entities (id, label, first_seen, last_seen, attributes)
                    VALUES (?, ?, ?, ?, '{}')
                    ON CONFLICT(id) DO UPDATE SET last_seen = ?
                ''', (entity_id, label, timestamp, timestamp, timestamp))
                conn.commit()
                conn.close()
            except Exception as e:
                logger.error(f"Insert entity failed: {e}")

    def insert_footprint(self, entity_id: str, timestamp: float, camera_id: str, x: float, y: float):
        """记录轨迹点"""
        with self._lock:
            try:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO footprints (entity_id, timestamp, camera_id, x, y)
                    VALUES (?, ?, ?, ?, ?)
                ''', (entity_id, timestamp, camera_id, x, y))
                conn.commit()
                conn.close()
            except Exception as e:
                logger.error(f"Insert footprint failed: {e}")

    def query_entity_history(self, entity_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """查询实体历史轨迹"""
        try:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT timestamp, camera_id, x, y FROM footprints
                WHERE entity_id = ?
                ORDER BY timestamp DESC LIMIT ?
            ''', (entity_id, limit))
            rows = cursor.fetchall()
            conn.close()
            return [{"timestamp": r[0], "camera": r[1], "pos": (r[2], r[3])} for r in rows]
        except Exception:
            return []

    def insert_performance_metric(self, op: str, duration: float, mem: float, cpu: float, extra: dict = None):
        """持久化性能指标"""
        with self._lock:
            try:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO performance_metrics (timestamp, operation, duration_ms, memory_mb, cpu_percent, extra_data)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (datetime.now().isoformat(), op, duration, mem, cpu, json.dumps(extra or {})))
                conn.commit()
                conn.close()
            except Exception as e:
                logger.error(f"Persist metric failed: {e}")

    def upsert_semantic_cache(self, key: str, response: str):
        """保存语义缓存"""
        with self._lock:
            try:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO vlm_semantic_cache (cache_key, response, timestamp)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET response = ?, timestamp = ?
                ''', (key, response, datetime.now().isoformat(), response, datetime.now().isoformat()))
                conn.commit()
                conn.close()
            except Exception as e:
                logger.error(f"Upsert semantic cache failed: {e}")

    def query_semantic_cache(self, key: str) -> Optional[str]:
        """查询语义缓存"""
        try:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('SELECT response FROM vlm_semantic_cache WHERE cache_key = ?', (key,))
            row = cursor.fetchone()
            conn.close()
            return row[0] if row else None
        except Exception:
            return None

_db_manager: DatabaseManager | None = None
_db_manager_lock = threading.Lock()


def get_database_manager(db_path: str = "data/system.db") -> DatabaseManager:
    global _db_manager
    with _db_manager_lock:
        if _db_manager is None:
            _db_manager = DatabaseManager(db_path)
        return _db_manager


class _LazyDatabaseManager:
    def __getattr__(self, name: str):
        return getattr(get_database_manager(), name)


# Backward-compatible lazy singleton proxy.
db_manager = _LazyDatabaseManager()
