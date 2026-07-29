#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/bi_stats_recorder.py — 时序 BI 统计数据记录器

职责：
  - 接收推理 stats 流，按时间粒度聚合写入本地 SQLite
  - 提供按时间范围、摄像头、类别的查询接口
  - 线程安全，无 GUI 依赖

表结构：
    detections(id, ts REAL, cam_id INT, class_name TEXT, count INT)
    alerts(id, ts REAL, cam_id INT, rule_id TEXT, rule_name TEXT)
"""
from __future__ import annotations

# Dynamic SQL expressions are selected only from _BUCKET_EXPRESSIONS; all caller
# values remain bound parameters.
# ruff: noqa: S608

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_BUCKET_EXPRESSIONS = {
    "minute": "strftime('%Y-%m-%d %H:%M', datetime(ts, 'unixepoch', 'localtime'))",
    "hour": "strftime('%Y-%m-%d %H:00', datetime(ts, 'unixepoch', 'localtime'))",
    "day": "strftime('%Y-%m-%d', datetime(ts, 'unixepoch', 'localtime'))",
}


def _bucket_expression(granularity: str) -> str:
    try:
        return _BUCKET_EXPRESSIONS[str(granularity)]
    except KeyError as exc:
        allowed = ", ".join(_BUCKET_EXPRESSIONS)
        raise ValueError(
            f"granularity must be one of {allowed}: {granularity!r}"
        ) from exc

_DEFAULT_DB_PATH = "data/bi_stats.db"


class BIStatsRecorder:
    """
    时序 BI 统计数据记录器（单例友好，线程安全）。

    典型用法::

        rec = BIStatsRecorder.instance()
        # 每帧推理 stats 回调：
        rec.record_stats(cam_id=0, class_counts={"person": 2, "car": 1})
        # 报警触发时：
        rec.record_alert(cam_id=0, rule_id="rule_001", rule_name="未戴安全帽")
        # 查询最近一小时的按分钟统计：
        rows = rec.query_detections(minutes=60, granularity="minute")
    """

    _instance: Optional["BIStatsRecorder"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, db_path: str = _DEFAULT_DB_PATH) -> "BIStatsRecorder":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(db_path)
            return cls._instance

    def __init__(self, db_path: str = _DEFAULT_DB_PATH) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._write_buf: list[tuple] = []
        self._alert_buf: list[tuple] = []
        self._buf_size = 30          # 每积攒 30 条才批量写入，减少 I/O
        self._last_flush = time.time()
        self._flush_interval = 5.0  # 最长 5 秒强制 flush 一次
        self._init_db()

    # ------------------------------------------------------------------
    # 数据库初始化
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts         REAL NOT NULL,
                    cam_id     INTEGER NOT NULL DEFAULT 0,
                    class_name TEXT NOT NULL,
                    count      INTEGER NOT NULL DEFAULT 1
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_det_ts ON detections(ts)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts         REAL NOT NULL,
                    cam_id     INTEGER NOT NULL DEFAULT 0,
                    rule_id    TEXT NOT NULL,
                    rule_name  TEXT NOT NULL DEFAULT ''
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alert_ts ON alerts(ts)")
            conn.commit()
        logger.info(f"[BIStats] 数据库已就绪: {self._db_path}")

    def _get_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), timeout=10)

    # ------------------------------------------------------------------
    # 写入 API
    # ------------------------------------------------------------------

    def record_stats(self, cam_id: int, class_counts: Dict[str, int],
                     ts: Optional[float] = None) -> None:
        """记录一帧的目标类别统计（批量缓冲写入）。"""
        ts = ts or time.time()
        with self._lock:
            for cls_name, cnt in class_counts.items():
                self._write_buf.append((ts, cam_id, cls_name, cnt))
            self._maybe_flush()

    def record_alert(self, cam_id: int, rule_id: str,
                     rule_name: str = "", ts: Optional[float] = None) -> None:
        """记录一次报警事件。"""
        ts = ts or time.time()
        with self._lock:
            self._alert_buf.append((ts, cam_id, rule_id, rule_name))
            self._maybe_flush()

    def _maybe_flush(self) -> None:
        """判断是否需要 flush（在锁内调用）。"""
        now = time.time()
        if (len(self._write_buf) >= self._buf_size
                or len(self._alert_buf) >= self._buf_size
                or now - self._last_flush >= self._flush_interval):
            self._flush()

    def flush(self) -> None:
        """强制 flush（线程安全公开接口）。"""
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        """将缓冲区批量写入 SQLite（在锁内调用）。"""
        if not self._write_buf and not self._alert_buf:
            return
        try:
            with self._get_conn() as conn:
                if self._write_buf:
                    conn.executemany(
                        "INSERT INTO detections(ts,cam_id,class_name,count) VALUES(?,?,?,?)",
                        self._write_buf,
                    )
                if self._alert_buf:
                    conn.executemany(
                        "INSERT INTO alerts(ts,cam_id,rule_id,rule_name) VALUES(?,?,?,?)",
                        self._alert_buf,
                    )
                conn.commit()
            self._write_buf.clear()
            self._alert_buf.clear()
            self._last_flush = time.time()
        except Exception as exc:
            logger.error(f"[BIStats] 批量写入失败: {exc}")

    # ------------------------------------------------------------------
    # 查询 API
    # ------------------------------------------------------------------

    def query_detections(
        self,
        minutes: int = 60,
        cam_id: Optional[int] = None,
        class_name: Optional[str] = None,
        granularity: str = "minute",   # "minute" | "hour" | "day"
    ) -> List[Dict]:
        """
        按时间粒度聚合查询检测量。

        Returns:
            List[{"bucket": str, "class_name": str, "cam_id": int, "total": int}]
        """
        since = time.time() - minutes * 60
        # SQLite 时间分桶
        bucket_expr = _bucket_expression(granularity)

        sql = f"""
            SELECT {bucket_expr} AS bucket,
                   class_name,
                   cam_id,
                   SUM(count) AS total
            FROM detections
            WHERE ts >= ?
        """
        params: list = [since]
        if cam_id is not None:
            sql += " AND cam_id = ?"
            params.append(cam_id)
        if class_name:
            sql += " AND class_name = ?"
            params.append(class_name)
        sql += " GROUP BY bucket, class_name, cam_id ORDER BY bucket"

        try:
            with self._get_conn() as conn:
                rows = conn.execute(sql, params).fetchall()
            return [
                {"bucket": r[0], "class_name": r[1], "cam_id": r[2], "total": r[3]}
                for r in rows
            ]
        except Exception as exc:
            logger.error(f"[BIStats] 查询检测量失败: {exc}")
            return []

    def query_alerts(
        self,
        minutes: int = 60,
        cam_id: Optional[int] = None,
        granularity: str = "hour",
    ) -> List[Dict]:
        """
        按时间粒度聚合查询报警次数。

        Returns:
            List[{"bucket": str, "rule_id": str, "cam_id": int, "count": int}]
        """
        since = time.time() - minutes * 60
        bucket_expr = _bucket_expression(granularity)

        sql = f"""
            SELECT {bucket_expr} AS bucket,
                   rule_id,
                   cam_id,
                   COUNT(*) AS cnt
            FROM alerts
            WHERE ts >= ?
        """
        params: list = [since]
        if cam_id is not None:
            sql += " AND cam_id = ?"
            params.append(cam_id)
        sql += " GROUP BY bucket, rule_id, cam_id ORDER BY bucket"

        try:
            with self._get_conn() as conn:
                rows = conn.execute(sql, params).fetchall()
            return [
                {"bucket": r[0], "rule_id": r[1], "cam_id": r[2], "count": r[3]}
                for r in rows
            ]
        except Exception as exc:
            logger.error(f"[BIStats] 查询报警次数失败: {exc}")
            return []

    def get_class_summary(self, minutes: int = 1440) -> Dict[str, int]:
        """返回过去 N 分钟各类别总检测量，按降序排列。"""
        rows = self.query_detections(minutes=minutes, granularity="day")
        summary: Dict[str, int] = {}
        for r in rows:
            summary[r["class_name"]] = summary.get(r["class_name"], 0) + r["total"]
        return dict(sorted(summary.items(), key=lambda x: x[1], reverse=True))

    def export_csv(self, output_path: str, minutes: int = 1440) -> bool:
        """将检测量数据导出为 CSV。"""
        import csv
        try:
            rows = self.query_detections(minutes=minutes, granularity="minute")
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=["bucket", "class_name", "cam_id", "total"])
                writer.writeheader()
                writer.writerows(rows)
            logger.info(f"[BIStats] 已导出 {len(rows)} 条数据到 {path}")
            return True
        except Exception as exc:
            logger.error(f"[BIStats] 导出 CSV 失败: {exc}")
            return False


__all__ = ["BIStatsRecorder"]
