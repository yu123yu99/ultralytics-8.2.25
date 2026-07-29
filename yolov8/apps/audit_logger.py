#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/audit_logger.py — 工业巡检时序审计日志（SQLite TSDB）

职责：
  - 以 SQLite 作为轻量级时序数据库，记录报警事件、检测统计、协议操作三张核心表
  - 全局单例、线程安全、异步写入（不阻塞推理主线程）
  - 提供时间范围查询、CSV 导出接口供 GUI 审计面板调用

数据库路径：从 config.yaml 读取，默认为 data/audit.db
严禁在此模块引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import csv
import io
import logging
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from yolov8.apps.audit_delivery import (
    AuditDeliveryMetrics,
    AuditRuntimeConfig,
    is_retryable_sqlite_error,
)

logger = logging.getLogger(__name__)

# ── 默认数据库路径 ────────────────────────────────────────────────────────────
_EXPORT_TABLES = {
    "alert_events": "triggered_at",
    "detection_stats": "ts",
    "ops_events": "ts",
    "protocol_ops": "ts",
}


# ── 数据结构 ──────────────────────────────────────────────────────────────────

@dataclass
class AlertLogRecord:
    rule_id: str
    rule_name: str
    triggered_at: float        # UNIX 时间戳
    matched_count: int
    matched_classes: str       # JSON list str
    actions_executed: str      # JSON list str
    modbus_addr: Optional[int] = None
    mqtt_topic: Optional[str] = None
    clip_path: Optional[str] = None   # NVR 取证录像文件路径
    camera_id: int = 0
    clip_status: str = "disabled"
    clip_error: Optional[str] = None


@dataclass
class DetectionStatsRecord:
    ts: float                  # UNIX 时间戳
    frame_id: int
    total_objects: int
    class_summary: str         # JSON {"person": 3, "car": 1}
    inference_ms: float


@dataclass
class ProtocolOpRecord:
    ts: float
    protocol: str              # "modbus" / "mqtt"
    operation: str             # "read" / "write" / "publish" / "subscribe"
    target: str                # "host:port" / "topic"
    payload: str
    success: bool


# ── 数据库 DDL ────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS alert_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id         TEXT    NOT NULL,
    rule_name       TEXT    NOT NULL,
    triggered_at    REAL    NOT NULL,
    matched_count   INTEGER NOT NULL DEFAULT 0,
    matched_classes TEXT    NOT NULL DEFAULT '[]',
    actions_executed TEXT   NOT NULL DEFAULT '[]',
    modbus_addr     INTEGER,
    mqtt_topic      TEXT,
    clip_path       TEXT,
    camera_id       INTEGER NOT NULL DEFAULT 0,
    clip_status     TEXT    NOT NULL DEFAULT 'disabled',
    clip_error      TEXT
);

CREATE TABLE IF NOT EXISTS detection_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL,
    frame_id        INTEGER NOT NULL,
    total_objects   INTEGER NOT NULL DEFAULT 0,
    class_summary   TEXT    NOT NULL DEFAULT '{}',
    inference_ms    REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS protocol_ops (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL,
    protocol        TEXT    NOT NULL,
    operation       TEXT    NOT NULL,
    target          TEXT    NOT NULL DEFAULT '',
    payload         TEXT    NOT NULL DEFAULT '',
    success         INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS ops_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL,
    event_type      TEXT    NOT NULL,
    payload         TEXT    NOT NULL DEFAULT '{}',
    prev_hash       TEXT    NOT NULL,
    curr_hash       TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alert_ts     ON alert_events(triggered_at);
CREATE INDEX IF NOT EXISTS idx_det_ts       ON detection_stats(ts);
CREATE INDEX IF NOT EXISTS idx_proto_ts     ON protocol_ops(ts);
CREATE INDEX IF NOT EXISTS idx_ops_ts       ON ops_events(ts);
"""


# ── 单例审计日志器（异步写入）────────────────────────────────────────────────

class AuditLogger:
    """
    工业巡检时序审计日志（全局单例，线程安全，异步写入）。

    用法::

        logger = AuditLogger.instance()
        logger.log_alert(record)
        logger.log_detection(record)
        logger.log_protocol(record)

        # 查询近 24 小时报警：
        rows = logger.query_alerts(start=time.time()-86400, end=time.time())
    """

    _instance: Optional["AuditLogger"] = None
    _lock = threading.Lock()

    @classmethod
    def existing_instance(cls) -> Optional["AuditLogger"]:
        """Return the current singleton without creating database resources."""
        with cls._lock:
            return cls._instance

    @classmethod
    def instance(cls, db_path: Optional[str] = None, cfg: Any = None) -> "AuditLogger":
        """获取全局单例（首次调用时初始化）。"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(db_path=db_path, cfg=cfg)
            elif cls._instance._closed or cls._instance._writer_error is not None:
                if cls._instance._writer_thread.is_alive():
                    raise RuntimeError("AuditLogger is still shutting down")
                cls._instance = cls(db_path=db_path, cfg=cfg)
            elif not cls._instance._matches_requested_configuration(db_path, cfg):
                raise RuntimeError(
                    "AuditLogger singleton is already running with different configuration"
                )
            return cls._instance

    def __init__(self, db_path: Optional[str] = None, cfg: Any = None) -> None:
        self._cfg = cfg if cfg is not None else self._load_default_config()
        runtime = AuditRuntimeConfig.from_getter(
            lambda key, default: self._read_cfg_value(self._cfg, key, default),
            db_path,
        )
        self._runtime_config = runtime
        self._db_path = runtime.db_path
        self._sqlite_timeout_sec = runtime.sqlite_timeout_sec
        self._queue_get_timeout_sec = runtime.queue_get_timeout_sec
        self._batch_size = runtime.batch_size
        self._flush_interval_sec = runtime.flush_interval_sec
        self._writer_join_timeout_sec = runtime.writer_join_timeout_sec
        self._queue_maxsize = runtime.queue_maxsize
        self._alert_enqueue_timeout_sec = runtime.alert_enqueue_timeout_sec
        self._clip_error_max_chars = runtime.clip_error_max_chars
        self._closed = False
        self._running = True
        self._writer_error: Optional[str] = None
        self._state_lock = threading.Lock()
        self._delivery_metrics = AuditDeliveryMetrics()

        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # [修复并发竞态] 确保表结构在实例创建结束前同步初始化完毕
        # 否则如果读线程毕毕可先于写入线程执行，会导致 "no such table" 错误
        try:
            with sqlite3.connect(str(self._db_path), timeout=self._sqlite_timeout_sec) as conn:
                conn.executescript(_DDL)
                self._migrate_alert_columns(conn)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_camera "
                    "ON alert_events(camera_id)"
                )
                conn.commit()
        except Exception as exc:
            logger.error(f"[AuditLogger] 同步创建数据表失败: {exc}")
            raise RuntimeError(
                f"Unable to initialize audit database at {self._db_path}"
            ) from exc

        # 异步写入队列（主线程只 put，后台线程消费）
        self._queue: queue.Queue = queue.Queue(maxsize=self._queue_maxsize)
        self._dropped_detection_records = 0

        # 读操作使用独立连接（同步，带锁）
        self._read_conn: Optional[sqlite3.Connection] = None
        self._read_lock = threading.Lock()

        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="AuditLogWriter"
        )
        self._writer_thread.start()

        logger.info(f"[AuditLogger] 初始化完成 → {self._db_path}")

    # ------------------------------------------------------------------
    # 写入 API（异步，非阻塞）
    # ------------------------------------------------------------------

    def log_alert(
        self,
        record: AlertLogRecord,
        on_persisted: Optional[Callable[[int, AlertLogRecord], None]] = None,
        on_failed: Optional[Callable[[AlertLogRecord, str], None]] = None,
    ) -> bool:
        """Queue an alert and optionally receive its exact row ID after commit."""
        with self._state_lock:
            if self._closed or self._writer_error is not None:
                self._delivery_metrics.dropped("alert")
                logger.error("[AuditLogger] 已关闭，拒绝写入报警: %s", record.rule_id)
                return False
            try:
                self._queue.put(
                    ("alert", record, on_persisted, on_failed),
                    timeout=self._alert_enqueue_timeout_sec,
                )
                self._delivery_metrics.accepted("alert")
                return True
            except queue.Full:
                self._delivery_metrics.dropped("alert")
                logger.error("[AuditLogger] 报警队列已满，写入失败: %s", record.rule_id)
                return False

    def log_detection(self, record: DetectionStatsRecord) -> bool:
        """记录一帧检测统计（异步，高频调用友好）。"""
        with self._state_lock:
            if self._closed or self._writer_error is not None:
                self._delivery_metrics.dropped("detection")
                return False
            try:
                self._queue.put_nowait(("detection", record))
                self._delivery_metrics.accepted("detection")
                return True
            except queue.Full:
                self._dropped_detection_records += 1
                dropped = self._delivery_metrics.dropped("detection")
                logger.warning(
                    "[AuditLogger] Detection audit queue is full; dropped records=%s",
                    dropped,
                )
                return False

    def log_protocol(self, record: ProtocolOpRecord) -> bool:
        """记录一次协议操作（异步）。"""
        with self._state_lock:
            if self._closed or self._writer_error is not None:
                self._delivery_metrics.dropped("protocol")
                return False
            try:
                self._queue.put_nowait(("protocol", record))
                self._delivery_metrics.accepted("protocol")
                return True
            except queue.Full:
                self._delivery_metrics.dropped("protocol")
                logger.warning("[AuditLogger] 协议日志队列已满，记录已丢弃")
                return False

    def get_delivery_stats(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of asynchronous delivery outcomes."""
        with self._state_lock:
            running = self._running
            closed = self._closed
            writer_error = self._writer_error
        return self._delivery_metrics.snapshot(
            queue_depth=self._queue.qsize(),
            running=running,
            closed=closed,
            writer_error=writer_error,
        )

    # ------------------------------------------------------------------
    # NVR 取证路径回写接口
    # ------------------------------------------------------------------

    def patch_clip_path(self, alert_db_id: int, clip_path: str) -> bool:
        """
        将已生成的取证录像路径同步写入对应的报警记录。
        由 NVRClipper.on_done 回调写入，确保审计表中每条报警均匹配到对应录像。
        """
        try:
            with self._read_lock:
                conn = self._get_read_conn()
                cursor = conn.execute(
                    """UPDATE alert_events
                       SET clip_path = ?, clip_status = 'ready', clip_error = NULL
                       WHERE id = ?""",
                    (clip_path, alert_db_id)
                )
                conn.commit()
            if cursor.rowcount != 1:
                logger.error("[AuditLogger] clip_path 回写目标不存在: id=%s", alert_db_id)
                return False
            logger.info(f"[AuditLogger] clip_path 已回写: id={alert_db_id} path={clip_path}")
            return True
        except Exception as exc:
            logger.error(f"[AuditLogger] patch_clip_path 失败: {exc}")
            return False

    def patch_clip_error(self, alert_db_id: int, error: str) -> bool:
        """Mark evidence generation as failed for one exact alert row."""
        error_text = str(error)[: max(1, self._clip_error_max_chars)]
        try:
            with self._read_lock:
                conn = self._get_read_conn()
                cursor = conn.execute(
                    """UPDATE alert_events
                       SET clip_path = NULL, clip_status = 'failed', clip_error = ?
                       WHERE id = ?""",
                    (error_text, alert_db_id),
                )
                conn.commit()
            if cursor.rowcount != 1:
                logger.error("[AuditLogger] clip_error 回写目标不存在: id=%s", alert_db_id)
                return False
            logger.warning(
                "[AuditLogger] 取证失败已回写: id=%s error=%s",
                alert_db_id,
                error_text,
            )
            return True
        except Exception as exc:
            logger.error("[AuditLogger] patch_clip_error 失败: %s", exc)
            return False

    def get_last_alert_id(self) -> Optional[int]:
        """返回 alert_events 表中最新插入的行 ID，供 NVRClipper 关联报警。"""
        try:
            with self._read_lock:
                conn = self._get_read_conn()
                cursor = conn.execute(
                    "SELECT id FROM alert_events ORDER BY id DESC LIMIT 1"
                )
                row = cursor.fetchone()
                return row[0] if row else None
        except Exception as exc:
            logger.error(f"[AuditLogger] get_last_alert_id 失败: {exc}")
            return None

    # ------------------------------------------------------------------
    # 查询 API（同步，供 GUI 调用）
    # ------------------------------------------------------------------

    def query_alerts(
        self,
        start: float,
        end: float,
        rule_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict]:
        """查询指定时间范围内的报警事件列表（含 clip_path 字段）。"""
        if limit is None:
            effective_limit = self._runtime_config.alert_query_limit
        else:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("alert query limit must be a positive integer")
            effective_limit = min(
                limit,
                self._runtime_config.alert_query_limit,
            )
        sql = """
            SELECT id, rule_id, rule_name, triggered_at,
                   matched_count, matched_classes, actions_executed,
                   modbus_addr, mqtt_topic, clip_path,
                   camera_id, clip_status, clip_error
            FROM alert_events
            WHERE triggered_at BETWEEN ? AND ?
        """
        params: list = [start, end]
        if rule_id:
            sql += " AND rule_id = ?"
            params.append(rule_id)
        sql += " ORDER BY triggered_at DESC LIMIT ?"
        params.append(effective_limit)
        return self._exec_read(sql, params)

    def query_alert_by_id(self, alert_id: int) -> Optional[Dict]:
        """Return one alert event without scanning the history window."""
        if (
            isinstance(alert_id, bool)
            or not isinstance(alert_id, int)
            or alert_id <= 0
        ):
            raise ValueError("alert_id must be a positive integer")
        rows = self._exec_read(
            """
            SELECT id, rule_id, rule_name, triggered_at,
                   matched_count, matched_classes, actions_executed,
                   modbus_addr, mqtt_topic, clip_path,
                   camera_id, clip_status, clip_error
            FROM alert_events
            WHERE id = ?
            LIMIT 1
            """,
            [alert_id],
        )
        return rows[0] if rows else None

    def query_detections(
        self, start: float, end: float
    ) -> List[Dict]:
        """查询指定时间范围内的检测统计（每帧）。"""
        sql = """
            SELECT id, ts, frame_id, total_objects, class_summary, inference_ms
            FROM detection_stats
            WHERE ts BETWEEN ? AND ?
            ORDER BY ts DESC LIMIT ?
        """
        return self._exec_read(
            sql,
            [start, end, self._runtime_config.detection_query_limit],
        )

    def query_protocol_ops(
        self, start: float, end: float, protocol: Optional[str] = None
    ) -> List[Dict]:
        """查询协议操作日志。"""
        sql = """
            SELECT id, ts, protocol, operation, target, payload, success
            FROM protocol_ops
            WHERE ts BETWEEN ? AND ?
        """
        params: list = [start, end]
        if protocol:
            sql += " AND protocol = ?"
            params.append(protocol)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(self._runtime_config.protocol_query_limit)
        return self._exec_read(sql, params)

    def query_ops_events(
        self, start: float, end: float, event_type: Optional[str] = None
    ) -> List[Dict]:
        """Query hash-chained operations events in the requested time range."""

        sql = """
            SELECT id, ts, event_type, payload, prev_hash, curr_hash
            FROM ops_events
            WHERE ts BETWEEN ? AND ?
        """
        params: list = [start, end]
        if event_type:
            sql += " AND event_type = ?"
            params.append(event_type)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(self._runtime_config.ops_query_limit)
        return self._exec_read(sql, params)

    def get_stats_summary(self, start: float, end: float) -> Dict:
        """获取时间范围内的统计摘要（告警数、平均推理耗时等）。"""
        with self._read_lock:
            try:
                conn = self._get_read_conn()
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM alert_events WHERE triggered_at BETWEEN ? AND ?",
                    [start, end],
                )
                alert_count = cursor.fetchone()[0]
                cursor = conn.execute(
                    "SELECT AVG(inference_ms), COUNT(*) "
                    "FROM detection_stats WHERE ts BETWEEN ? AND ?",
                    [start, end],
                )
                row = cursor.fetchone()
                avg_ms = row[0] or 0.0
                frame_count = row[1]
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM protocol_ops WHERE ts BETWEEN ? AND ?",
                    [start, end],
                )
                proto_ops = cursor.fetchone()[0]
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM ops_events WHERE ts BETWEEN ? AND ?",
                    [start, end],
                )
                ops_events = cursor.fetchone()[0]
            except Exception as exc:
                logger.error("[AuditLogger] 统计摘要查询失败: %s", exc)
                return {}
        return {
            "alert_count": alert_count,
            "frame_count": frame_count,
            "avg_inference_ms": round(avg_ms, 2),
            "protocol_ops": proto_ops,
            "ops_events": ops_events,
        }

    def export_csv(self, table: str, start: float, end: float) -> str:
        """
        将指定表在时间范围内的数据导出为 CSV 字符串。
        table: "alert_events" / "detection_stats" / "protocol_ops" / "ops_events"
        """
        table_name = str(table).strip()
        try:
            ts_col = _EXPORT_TABLES[table_name]
        except KeyError as exc:
            allowed = ", ".join(sorted(_EXPORT_TABLES))
            raise ValueError(f"不支持导出的审计表: {table!r}; 可选值: {allowed}") from exc
        query = (
            f"SELECT * FROM {table_name} WHERE {ts_col} BETWEEN ? AND ? "  # noqa: S608
            f"ORDER BY {ts_col} DESC"
        )
        rows = self._exec_read(
            query,
            [start, end]
        )
        if not rows:
            return ""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()

    def close(self) -> bool:
        """优雅停止后台写入线程。"""
        with self._state_lock:
            if not self._closed:
                self._closed = True
                self._running = False
                try:
                    self._queue.put(None, timeout=self._alert_enqueue_timeout_sec)
                except queue.Full:
                    logger.warning("[AuditLogger] 关闭时队列仍满，将等待写线程自行排空")
        if threading.current_thread() is not self._writer_thread:
            self._writer_thread.join(timeout=self._writer_join_timeout_sec)
        is_alive = getattr(self._writer_thread, "is_alive", lambda: False)
        if is_alive():
            logger.error(
                "[AuditLogger] 写线程未在 %.2fs 内退出",
                self._writer_join_timeout_sec,
            )
            return False
        with self._read_lock:
            if self._read_conn:
                self._read_conn.close()
                self._read_conn = None
        with type(self)._lock:
            if type(self)._instance is self:
                type(self)._instance = None
        return True

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    def _writer_loop(self) -> None:
        """后台写入线程：消费队列，批量提交到 SQLite。"""
        conn: Optional[sqlite3.Connection] = None
        batch: list = []
        try:
            conn = sqlite3.connect(
                str(self._db_path),
                check_same_thread=False,
                timeout=self._sqlite_timeout_sec,
            )
            last_commit = time.monotonic()

            while self._running or not self._queue.empty():
                try:
                    item = self._queue.get(timeout=self._queue_get_timeout_sec)
                    if item is None:
                        break
                    batch.append(item)
                except queue.Empty:
                    pass

                now = time.monotonic()
                if batch and (
                    len(batch) >= self._batch_size
                    or now - last_commit >= self._flush_interval_sec
                ):
                    self._flush(conn, batch)
                    batch.clear()
                    last_commit = now

            if batch:
                self._flush(conn, batch)
                batch.clear()
        except Exception as exc:
            logger.critical(
                "[AuditLogger] Writer thread stopped unexpectedly: %s",
                exc,
                exc_info=True,
            )
            with self._state_lock:
                self._running = False
                self._writer_error = str(exc)
                self._delivery_metrics.writer_failed(exc)
            pending = list(batch)
            while True:
                try:
                    queued = self._queue.get_nowait()
                except queue.Empty:
                    break
                if queued is not None:
                    pending.append(queued)
            if pending:
                self._mark_batch_failed(pending, exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as exc:
                    logger.warning("[AuditLogger] Failed to close writer connection: %s", exc)

    def _flush(self, conn: sqlite3.Connection, batch: list) -> bool:
        for attempt in range(self._runtime_config.write_retry_attempts + 1):
            try:
                persisted_callbacks = self._write_batch_once(conn, batch)
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception as rollback_exc:
                    logger.critical(
                        "[AuditLogger] Database rollback failed: %s", rollback_exc
                    )
                can_retry = (
                    attempt < self._runtime_config.write_retry_attempts
                    and is_retryable_sqlite_error(exc)
                )
                if can_retry:
                    retry_number = attempt + 1
                    self._delivery_metrics.retried(exc)
                    delay = self._runtime_config.retry_delay(retry_number)
                    logger.warning(
                        "[AuditLogger] SQLite write busy; retry %s/%s in %.3fs: %s",
                        retry_number,
                        self._runtime_config.write_retry_attempts,
                        delay,
                        exc,
                    )
                    if delay:
                        time.sleep(delay)
                    continue
                if isinstance(exc, sqlite3.IntegrityError) and len(batch) > 1:
                    midpoint = len(batch) // 2
                    logger.warning(
                        "[AuditLogger] Isolating invalid record from batch of %s: %s",
                        len(batch),
                        exc,
                    )
                    left_ok = self._flush(conn, batch[:midpoint])
                    right_ok = self._flush(conn, batch[midpoint:])
                    return left_ok and right_ok
                logger.error("[AuditLogger] 数据批量写入失败: %s", exc)
                self._mark_batch_failed(batch, exc)
                return False

            self._delivery_metrics.persisted([item[0] for item in batch])
            for callback, alert_id, record in persisted_callbacks:
                try:
                    callback(alert_id, record)
                except Exception as exc:
                    logger.warning(
                        "[AuditLogger] 报警持久化回调失败: id=%s error=%s",
                        alert_id,
                        exc,
                        exc_info=True,
                    )
            return True
        return False

    def _write_batch_once(
        self, conn: sqlite3.Connection, batch: list
    ) -> list[tuple[Callable, int, AlertLogRecord]]:
        persisted_callbacks = []
        conn.execute("BEGIN IMMEDIATE")
        for item in batch:
            kind, record = item[:2]
            callback = item[2] if len(item) > 2 else None
            if kind == "alert":
                cursor = conn.execute(
                    """INSERT INTO alert_events
                       (rule_id, rule_name, triggered_at, matched_count,
                        matched_classes, actions_executed, modbus_addr, mqtt_topic,
                        clip_path, camera_id, clip_status, clip_error)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        record.rule_id,
                        record.rule_name,
                        record.triggered_at,
                        record.matched_count,
                        record.matched_classes,
                        record.actions_executed,
                        record.modbus_addr,
                        record.mqtt_topic,
                        record.clip_path,
                        record.camera_id,
                        record.clip_status,
                        record.clip_error,
                    ),
                )
                if callback is not None:
                    persisted_callbacks.append(
                        (callback, int(cursor.lastrowid), record)
                    )
            elif kind == "detection":
                conn.execute(
                    """INSERT INTO detection_stats
                       (ts, frame_id, total_objects, class_summary, inference_ms)
                       VALUES (?,?,?,?,?)""",
                    (
                        record.ts,
                        record.frame_id,
                        record.total_objects,
                        record.class_summary,
                        record.inference_ms,
                    ),
                )
            elif kind == "protocol":
                conn.execute(
                    """INSERT INTO protocol_ops
                       (ts, protocol, operation, target, payload, success)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        record.ts,
                        record.protocol,
                        record.operation,
                        record.target,
                        record.payload,
                        int(record.success),
                    ),
                )
            elif kind == "ops":
                self._insert_ops_event(conn, record)
            else:
                raise ValueError(f"Unsupported audit record kind: {kind!r}")
        return persisted_callbacks

    @staticmethod
    def _insert_ops_event(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
        import hashlib

        cursor = conn.execute(
            "SELECT curr_hash FROM ops_events ORDER BY id DESC LIMIT 1"
        )
        row = cursor.fetchone()
        prev_hash = row[0] if row else "0" * 64
        ts = record["ts"]
        event_type = record["event_type"]
        payload_str = record["payload"]
        raw_data = f"{ts}|{event_type}|{payload_str}|{prev_hash}"
        curr_hash = hashlib.sha256(raw_data.encode("utf-8")).hexdigest()
        conn.execute(
            """INSERT INTO ops_events
               (ts, event_type, payload, prev_hash, curr_hash)
               VALUES (?,?,?,?,?)""",
            (ts, event_type, payload_str, prev_hash, curr_hash),
        )

    def _mark_batch_failed(self, batch: list, error: BaseException) -> None:
        self._delivery_metrics.failed([item[0] for item in batch], error)
        for item in batch:
            if item[0] != "alert" or len(item) <= 3 or item[3] is None:
                continue
            callback = item[3]
            record = item[1]
            try:
                callback(record, str(error))
            except Exception as callback_exc:
                logger.warning(
                    "[AuditLogger] 报警持久化失败回调异常: %s",
                    callback_exc,
                    exc_info=True,
                )

    def _get_read_conn(self) -> sqlite3.Connection:
        if self._read_conn is None:
            self._read_conn = sqlite3.connect(
                str(self._db_path),
                check_same_thread=False,
                timeout=self._sqlite_timeout_sec
            )
            self._read_conn.row_factory = sqlite3.Row
        return self._read_conn

    def _exec_read(self, sql: str, params: list) -> List[Dict]:
        with self._read_lock:
            try:
                conn = self._get_read_conn()
                cursor = conn.execute(sql, params)
                return [dict(row) for row in cursor.fetchall()]
            except Exception as exc:
                logger.error(f"[AuditLogger] 查询失败: {exc}")
                return []

    def _matches_requested_configuration(
        self, db_path: Optional[str], cfg: Any
    ) -> bool:
        if db_path is None and cfg is None:
            return True
        source = self._cfg if cfg is None else cfg
        requested = AuditRuntimeConfig.from_getter(
            lambda key, default: self._read_cfg_value(source, key, default),
            db_path,
        )
        return requested.signature == self._runtime_config.signature

    @staticmethod
    def _read_cfg_value(cfg: Any, key: str, default: Any) -> Any:
        if cfg is None:
            return default
        try:
            if isinstance(cfg, dict):
                if key in cfg:
                    return cfg[key]
                value: Any = cfg
                for part in key.split("."):
                    if not isinstance(value, dict) or part not in value:
                        return default
                    value = value[part]
                return value
            return cfg.get(key, default)
        except Exception:
            return default

    def _get_cfg(self, key: str, default: Any) -> Any:
        return self._read_cfg_value(self._cfg, key, default)

    @staticmethod
    def _migrate_alert_columns(conn: sqlite3.Connection) -> None:
        existing = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(alert_events)")
        }
        migrations = {
            "clip_path": "TEXT",
            "camera_id": "INTEGER NOT NULL DEFAULT 0",
            "clip_status": "TEXT NOT NULL DEFAULT 'disabled'",
            "clip_error": "TEXT",
        }
        for column, definition in migrations.items():
            if column in existing:
                continue
            conn.execute(
                f"ALTER TABLE alert_events ADD COLUMN {column} {definition}"
            )
            logger.info("[AuditLogger] 已自动迁移: 添加 %s 列", column)
        conn.execute(
            """UPDATE alert_events
               SET clip_status = 'ready', clip_error = NULL
               WHERE clip_path IS NOT NULL
                 AND TRIM(clip_path) <> ''
                 AND clip_status = 'disabled'"""
        )

    @staticmethod
    def _load_default_config() -> Any:
        try:
            from yolov8.utils.common.env_config import get_config_manager

            return get_config_manager()
        except Exception:
            return None

    def log_ops_event(self, event_type: str, payload: Dict[str, Any]) -> bool:
        """记录运维治理、自愈、热重载与集群变更事件，自动构建加密哈希链"""
        import json
        record = {
            "ts": time.time(),
            "event_type": event_type,
            "payload": json.dumps(payload, ensure_ascii=False)
        }
        with self._state_lock:
            if self._closed or self._writer_error is not None:
                self._delivery_metrics.dropped("ops")
                return False
            try:
                self._queue.put_nowait(("ops", record))
                self._delivery_metrics.accepted("ops")
                return True
            except queue.Full:
                self._delivery_metrics.dropped("ops")
                logger.warning("[AuditLogger] 运维日志队列已满，记录已丢弃")
                return False

    def verify_ledger_integrity(self) -> bool:
        """验证加密哈希链表审计日志的完整性，发现任何篡改返回 False"""
        import hashlib
        try:
            with self._read_lock:
                conn = self._get_read_conn()
                cursor = conn.execute("SELECT id, ts, event_type, payload, prev_hash, curr_hash FROM ops_events ORDER BY id ASC")
                rows = cursor.fetchall()
                
                expected_prev_hash = "0" * 64
                for row in rows:
                    row_id = row["id"]
                    ts = row["ts"]
                    event_type = row["event_type"]
                    payload_str = row["payload"]
                    prev_hash = row["prev_hash"]
                    curr_hash = row["curr_hash"]
                    
                    if prev_hash != expected_prev_hash:
                        logger.error(f"[AuditLogger] 完整性校验失败：记录 id={row_id} 的 prev_hash 不匹配！"
                                     f" 期望: {expected_prev_hash}, 实际: {prev_hash}")
                        return False
                        
                    raw_data = f"{ts}|{event_type}|{payload_str}|{prev_hash}"
                    recalculated_hash = hashlib.sha256(raw_data.encode("utf-8")).hexdigest()
                    if recalculated_hash != curr_hash:
                        logger.error(f"[AuditLogger] 完整性校验失败：记录 id={row_id} 的哈希值已被篡改！"
                                     f" 重新计算: {recalculated_hash}, 实际: {curr_hash}")
                        return False
                        
                    expected_prev_hash = curr_hash
            return True
        except Exception as e:
            logger.error(f"[AuditLogger] 验证完整性时发生异常: {e}")
            return False


__all__ = [
    "AuditLogger",
    "AlertLogRecord",
    "DetectionStatsRecord",
    "ProtocolOpRecord",
]
