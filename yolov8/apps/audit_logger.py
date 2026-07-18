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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── 默认数据库路径 ────────────────────────────────────────────────────────────
_DEFAULT_DB = "data/audit.db"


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
    def instance(cls, db_path: Optional[str] = None, cfg: Any = None) -> "AuditLogger":
        """获取全局单例（首次调用时初始化）。"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(db_path=db_path, cfg=cfg)
            return cls._instance

    def __init__(self, db_path: Optional[str] = None, cfg: Any = None) -> None:
        self._cfg = cfg or self._load_default_config()
        path_str = (
            db_path
            or self._get_cfg("audit.db_path", _DEFAULT_DB)
        )
        self._db_path = Path(path_str)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite_timeout_sec = float(self._get_cfg("audit.sqlite_timeout_sec", 5.0))
        self._queue_get_timeout_sec = float(self._get_cfg("audit.queue_get_timeout_sec", 0.5))
        self._batch_size = int(self._get_cfg("audit.batch_size", 50))
        self._flush_interval_sec = float(self._get_cfg("audit.flush_interval_sec", 0.5))
        self._writer_join_timeout_sec = float(self._get_cfg("audit.writer_join_timeout_sec", 5.0))
        self._queue_maxsize = int(self._get_cfg("audit.queue_maxsize", 10000))
        self._alert_enqueue_timeout_sec = float(
            self._get_cfg("audit.alert_enqueue_timeout_sec", 0.25)
        )
        self._clip_error_max_chars = int(
            self._get_cfg("audit.clip_error_max_chars", 1000)
        )
        self._closed = False
        self._state_lock = threading.Lock()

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
        self._running = True
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="AuditLogWriter"
        )
        self._writer_thread.start()

        # 读操作使用独立连接（同步，带锁）
        self._read_conn: Optional[sqlite3.Connection] = None
        self._read_lock = threading.Lock()

        logger.info(f"[AuditLogger] 初始化完成 → {self._db_path}")

    # ------------------------------------------------------------------
    # 写入 API（异步，非阻塞）
    # ------------------------------------------------------------------

    def log_alert(
        self,
        record: AlertLogRecord,
        on_persisted: Optional[Callable[[int, AlertLogRecord], None]] = None,
    ) -> bool:
        """Queue an alert and optionally receive its exact row ID after commit."""
        with self._state_lock:
            if self._closed:
                logger.error("[AuditLogger] 已关闭，拒绝写入报警: %s", record.rule_id)
                return False
            try:
                self._queue.put(
                    ("alert", record, on_persisted),
                    timeout=self._alert_enqueue_timeout_sec,
                )
                return True
            except queue.Full:
                logger.error("[AuditLogger] 报警队列已满，写入失败: %s", record.rule_id)
                return False

    def log_detection(self, record: DetectionStatsRecord) -> None:
        """记录一帧检测统计（异步，高频调用友好）。"""
        with self._state_lock:
            if self._closed:
                return
            try:
                self._queue.put_nowait(("detection", record))
            except queue.Full:
                pass  # 队列满时静默丢弃，不阻塞推理线程

    def log_protocol(self, record: ProtocolOpRecord) -> None:
        """记录一次协议操作（异步）。"""
        with self._state_lock:
            if self._closed:
                return
            try:
                self._queue.put_nowait(("protocol", record))
            except queue.Full:
                logger.warning("[AuditLogger] 协议日志队列已满，记录已丢弃")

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
        self, start: float, end: float, rule_id: Optional[str] = None
    ) -> List[Dict]:
        """查询指定时间范围内的报警事件列表（含 clip_path 字段）。"""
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
        sql += " ORDER BY triggered_at DESC LIMIT 1000"
        return self._exec_read(sql, params)

    def query_detections(
        self, start: float, end: float
    ) -> List[Dict]:
        """查询指定时间范围内的检测统计（每帧）。"""
        sql = """
            SELECT id, ts, frame_id, total_objects, class_summary, inference_ms
            FROM detection_stats
            WHERE ts BETWEEN ? AND ?
            ORDER BY ts DESC LIMIT 5000
        """
        return self._exec_read(sql, [start, end])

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
        sql += " ORDER BY ts DESC LIMIT 2000"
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
        sql += " ORDER BY ts DESC LIMIT 2000"
        return self._exec_read(sql, params)

    def get_stats_summary(self, start: float, end: float) -> Dict:
        """获取时间范围内的统计摘要（告警数、平均推理耗时等）。"""
        conn = self._get_read_conn()
        try:
            cursor = conn.execute(
                "SELECT COUNT(*) FROM alert_events WHERE triggered_at BETWEEN ? AND ?",
                [start, end]
            )
            alert_count = cursor.fetchone()[0]
            cursor = conn.execute(
                "SELECT AVG(inference_ms), COUNT(*) FROM detection_stats WHERE ts BETWEEN ? AND ?",
                [start, end]
            )
            row = cursor.fetchone()
            avg_ms = row[0] or 0.0
            frame_count = row[1]
            cursor = conn.execute(
                "SELECT COUNT(*) FROM protocol_ops WHERE ts BETWEEN ? AND ?",
                [start, end]
            )
            proto_ops = cursor.fetchone()[0]
            cursor = conn.execute(
                "SELECT COUNT(*) FROM ops_events WHERE ts BETWEEN ? AND ?",
                [start, end]
            )
            ops_events = cursor.fetchone()[0]
        except Exception as exc:
            logger.error(f"[AuditLogger] 统计摘要查询失败: {exc}")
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
        table: "alert_events" / "detection_stats" / "protocol_ops"
        """
        ts_col = "triggered_at" if table == "alert_events" else "ts"
        rows = self._exec_read(
            f"SELECT * FROM {table} WHERE {ts_col} BETWEEN ? AND ? ORDER BY {ts_col} DESC",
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
        return True

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    def _writer_loop(self) -> None:
        """后台写入线程：消费队列，批量提交到 SQLite。"""
        # 注意：不再这里执行 _DDL，改为在 __init__ 中同步执行以防止竞态条件
        conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            timeout=self._sqlite_timeout_sec,
        )

        batch: list = []
        last_commit = time.time()

        while self._running or not self._queue.empty():
            try:
                item = self._queue.get(timeout=self._queue_get_timeout_sec)
                if item is None:  # 哨兵：退出信号
                    break
                batch.append(item)
            except queue.Empty:
                pass

            now = time.time()
            # 每 0.5 秒或积累 50 条时批量提交
            if batch and (len(batch) >= self._batch_size or now - last_commit >= self._flush_interval_sec):
                self._flush(conn, batch)
                batch.clear()
                last_commit = now

        # 退出前刷新残余
        if batch:
            self._flush(conn, batch)
        conn.commit()
        conn.close()

    def _flush(self, conn: sqlite3.Connection, batch: list) -> None:
        persisted_callbacks = []
        try:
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
                        (record.rule_id, record.rule_name, record.triggered_at,
                         record.matched_count, record.matched_classes,
                         record.actions_executed,
                         record.modbus_addr, record.mqtt_topic,
                         record.clip_path, record.camera_id, record.clip_status,
                         record.clip_error)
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
                        (record.ts, record.frame_id, record.total_objects,
                         record.class_summary, record.inference_ms)
                    )
                elif kind == "protocol":
                    conn.execute(
                        """INSERT INTO protocol_ops
                           (ts, protocol, operation, target, payload, success)
                           VALUES (?,?,?,?,?,?)""",
                        (record.ts, record.protocol, record.operation,
                         record.target, record.payload, int(record.success))
                    )
                elif kind == "ops":
                    # 查询当前表中的最后一条 curr_hash 作为 prev_hash
                    cursor = conn.execute("SELECT curr_hash FROM ops_events ORDER BY id DESC LIMIT 1")
                    row = cursor.fetchone()
                    prev_hash = row[0] if row else "0" * 64
                    
                    import hashlib
                    ts = record["ts"]
                    event_type = record["event_type"]
                    payload_str = record["payload"]
                    
                    raw_data = f"{ts}|{event_type}|{payload_str}|{prev_hash}"
                    curr_hash = hashlib.sha256(raw_data.encode("utf-8")).hexdigest()
                    
                    conn.execute(
                        """INSERT INTO ops_events
                           (ts, event_type, payload, prev_hash, curr_hash)
                           VALUES (?,?,?,?,?)""",
                        (ts, event_type, payload_str, prev_hash, curr_hash)
                    )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            logger.error(f"[AuditLogger] 数据批量写入失败: {exc}")
            return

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

    def _get_cfg(self, key: str, default: Any) -> Any:
        cfg = self._cfg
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

    def log_ops_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        """记录运维治理、自愈、热重载与集群变更事件，自动构建加密哈希链"""
        import json
        record = {
            "ts": time.time(),
            "event_type": event_type,
            "payload": json.dumps(payload, ensure_ascii=False)
        }
        with self._state_lock:
            if self._closed:
                return
            try:
                self._queue.put_nowait(("ops", record))
            except queue.Full:
                logger.warning("[AuditLogger] 运维日志队列已满，记录已丢弃")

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
