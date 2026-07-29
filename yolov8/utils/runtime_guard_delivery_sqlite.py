"""SQLite repository for Runtime Guard notification delivery attempts."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Iterable

from yolov8.utils.ops_feature_hub_records_runtime import (
    RuntimeGuardNotificationDeliveryRecord,
)
from yolov8.utils.runtime_guard_delivery_lock import (
    runtime_guard_delivery_operation_lock,
)

CURRENT_SCHEMA_VERSION = 1

_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runtime_guard_delivery_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_MIGRATION_1 = """
CREATE TABLE IF NOT EXISTS runtime_guard_deliveries (
    sequence_no INTEGER PRIMARY KEY AUTOINCREMENT,
    delivery_id TEXT NOT NULL UNIQUE,
    event_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    attempted_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    status TEXT NOT NULL,
    channels_json TEXT NOT NULL,
    channel_results_json TEXT NOT NULL,
    channel_latency_ms_json TEXT NOT NULL,
    failed_channels_json TEXT NOT NULL,
    sla_ms REAL NOT NULL,
    sla_breached INTEGER NOT NULL,
    error TEXT NOT NULL,
    dead_letter INTEGER NOT NULL,
    escalation_ticket_id TEXT NOT NULL,
    escalation_level INTEGER NOT NULL,
    escalation_assignee TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_guard_delivery_channels (
    delivery_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    result INTEGER,
    latency_ms REAL,
    PRIMARY KEY (delivery_id, channel),
    FOREIGN KEY (delivery_id)
        REFERENCES runtime_guard_deliveries(delivery_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runtime_guard_delivery_completed
    ON runtime_guard_deliveries(completed_at DESC, sequence_no DESC);
CREATE INDEX IF NOT EXISTS idx_runtime_guard_delivery_event_completed
    ON runtime_guard_deliveries(event_id, completed_at DESC, sequence_no DESC);
CREATE INDEX IF NOT EXISTS idx_runtime_guard_delivery_status_completed
    ON runtime_guard_deliveries(status, completed_at DESC, sequence_no DESC);
CREATE INDEX IF NOT EXISTS idx_runtime_guard_delivery_channel
    ON runtime_guard_delivery_channels(channel, delivery_id);
CREATE INDEX IF NOT EXISTS idx_runtime_guard_delivery_channel_latency
    ON runtime_guard_delivery_channels(channel, latency_ms);
"""

_MIGRATIONS = {1: _MIGRATION_1}

_INSERT_DELIVERY = """
INSERT OR IGNORE INTO runtime_guard_deliveries (
    delivery_id, event_id, attempt_number, attempted_at, completed_at,
    latency_ms, status, channels_json, channel_results_json,
    channel_latency_ms_json, failed_channels_json, sla_ms, sla_breached,
    error, dead_letter, escalation_ticket_id, escalation_level,
    escalation_assignee
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_SELECT_DELIVERY = """
SELECT
    d.delivery_id, d.event_id, d.attempt_number, d.attempted_at,
    d.completed_at, d.latency_ms, d.status, d.channels_json,
    d.channel_results_json, d.channel_latency_ms_json,
    d.failed_channels_json, d.sla_ms, d.sla_breached, d.error,
    d.dead_letter, d.escalation_ticket_id, d.escalation_level,
    d.escalation_assignee
FROM runtime_guard_deliveries AS d
"""


def _json_dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_value(value: object, fallback):
    try:
        decoded = json.loads(str(value or ""))
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback
    return decoded if isinstance(decoded, type(fallback)) else fallback


def _finite_non_negative(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def _delivery_values(record: RuntimeGuardNotificationDeliveryRecord) -> tuple:
    return (
        str(record.delivery_id),
        str(record.event_id),
        int(record.attempt_number),
        str(record.attempted_at),
        str(record.completed_at),
        _finite_non_negative(record.latency_ms) or 0.0,
        str(record.status),
        _json_dump(list(record.channels)),
        _json_dump(dict(record.channel_results)),
        _json_dump(dict(record.channel_latency_ms)),
        _json_dump(list(record.failed_channels)),
        _finite_non_negative(record.sla_ms) or 0.0,
        int(bool(record.sla_breached)),
        str(record.error),
        int(bool(record.dead_letter)),
        str(record.escalation_ticket_id),
        int(record.escalation_level),
        str(record.escalation_assignee),
    )


def _delivery_channels(record: RuntimeGuardNotificationDeliveryRecord):
    results = {str(name or "").strip().lower(): value for name, value in dict(record.channel_results or {}).items()}
    latencies = {
        str(name or "").strip().lower(): value for name, value in dict(record.channel_latency_ms or {}).items()
    }
    names = dict.fromkeys(
        [
            *[str(name or "").strip().lower() for name in record.channels],
            *[str(name or "").strip().lower() for name in results],
            *[str(name or "").strip().lower() for name in latencies],
        ]
    )
    for name in names:
        if not name:
            continue
        result = results.get(name)
        encoded_result = None if result is None else int(bool(result))
        yield (
            str(record.delivery_id),
            name,
            encoded_result,
            _finite_non_negative(latencies.get(name)),
        )


def _record_from_row(row: sqlite3.Row) -> RuntimeGuardNotificationDeliveryRecord:
    channel_results = _json_value(row["channel_results_json"], {})
    normalized_results = {str(name): value if value is None else bool(value) for name, value in channel_results.items()}
    channel_latencies = _json_value(row["channel_latency_ms_json"], {})
    normalized_latencies = {
        str(name): latency
        for name, value in channel_latencies.items()
        if (latency := _finite_non_negative(value)) is not None
    }
    return RuntimeGuardNotificationDeliveryRecord(
        delivery_id=str(row["delivery_id"]),
        event_id=str(row["event_id"]),
        attempt_number=int(row["attempt_number"] or 0),
        attempted_at=str(row["attempted_at"] or ""),
        completed_at=str(row["completed_at"] or ""),
        latency_ms=_finite_non_negative(row["latency_ms"]) or 0.0,
        status=str(row["status"] or "failed"),
        channels=[str(value) for value in _json_value(row["channels_json"], [])],
        channel_results=normalized_results,
        channel_latency_ms=normalized_latencies,
        failed_channels=[str(value) for value in _json_value(row["failed_channels_json"], [])],
        sla_ms=_finite_non_negative(row["sla_ms"]) or 0.0,
        sla_breached=bool(row["sla_breached"]),
        error=str(row["error"] or ""),
        dead_letter=bool(row["dead_letter"]),
        escalation_ticket_id=str(row["escalation_ticket_id"] or ""),
        escalation_level=int(row["escalation_level"] or 0),
        escalation_assignee=str(row["escalation_assignee"] or ""),
    )


class RuntimeGuardDeliveryRepository:
    """Short-lived-connection SQLite repository safe for threads and processes."""

    def __init__(
        self,
        db_path: Path,
        *,
        busy_timeout_ms: int,
        operation_lock_timeout_seconds: float = 30.0,
        operation_lock_poll_seconds: float = 0.05,
    ) -> None:
        self.db_path = Path(db_path)
        self.busy_timeout_ms = max(int(busy_timeout_ms), 0)
        self.operation_lock_timeout_seconds = max(
            float(operation_lock_timeout_seconds),
            0.0,
        )
        self.operation_lock_poll_seconds = max(
            float(operation_lock_poll_seconds),
            0.001,
        )

    def operation_lock(self):
        return runtime_guard_delivery_operation_lock(
            self.db_path,
            timeout_seconds=self.operation_lock_timeout_seconds,
            poll_seconds=self.operation_lock_poll_seconds,
        )

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=max(self.busy_timeout_ms / 1000.0, 0.001),
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.operation_lock():
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = NORMAL")
                connection.executescript(_BASE_SCHEMA)
                row = connection.execute(
                    """
                    SELECT value FROM runtime_guard_delivery_meta
                    WHERE key = 'schema_version'
                    """,
                ).fetchone()
                try:
                    schema_version = int(row["value"] if row is not None else 0)
                except (TypeError, ValueError, OverflowError):
                    schema_version = 0
                if schema_version > CURRENT_SCHEMA_VERSION:
                    raise RuntimeError("运行守护投递库版本高于当前程序支持版本：" f"{schema_version} > {CURRENT_SCHEMA_VERSION}")
                for target_version in range(
                    schema_version + 1,
                    CURRENT_SCHEMA_VERSION + 1,
                ):
                    connection.executescript(_MIGRATIONS[target_version])
                    connection.execute(
                        """
                        INSERT INTO runtime_guard_delivery_meta(key, value)
                        VALUES ('schema_version', ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        (str(target_version),),
                    )
                    connection.execute(f"PRAGMA user_version = {target_version}")
                connection.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

    @staticmethod
    def _insert_on_connection(
        connection: sqlite3.Connection,
        record: RuntimeGuardNotificationDeliveryRecord,
    ) -> bool:
        cursor = connection.execute(_INSERT_DELIVERY, _delivery_values(record))
        if cursor.rowcount <= 0:
            return False
        connection.executemany(
            """
            INSERT OR REPLACE INTO runtime_guard_delivery_channels (
                delivery_id, channel, result, latency_ms
            ) VALUES (?, ?, ?, ?)
            """,
            list(_delivery_channels(record)),
        )
        return True

    @staticmethod
    def _prune(connection: sqlite3.Connection, history_limit: int) -> None:
        connection.execute(
            """
            DELETE FROM runtime_guard_deliveries
            WHERE sequence_no IN (
                SELECT sequence_no
                FROM runtime_guard_deliveries
                ORDER BY completed_at DESC, sequence_no DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (max(int(history_limit), 1),),
        )

    def insert(
        self,
        record: RuntimeGuardNotificationDeliveryRecord,
        *,
        history_limit: int,
    ) -> bool:
        with self.operation_lock():
            with self._connect() as connection:
                inserted = self._insert_on_connection(connection, record)
                self._prune(connection, history_limit)
        return inserted

    def metadata_value(self, key: str) -> str:
        with self.operation_lock():
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM runtime_guard_delivery_meta WHERE key = ?",
                    (str(key),),
                ).fetchone()
        return "" if row is None else str(row["value"] or "")

    def set_metadata(self, key: str, value: object) -> None:
        with self.operation_lock():
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO runtime_guard_delivery_meta(key, value)
                    VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (str(key), str(value)),
                )

    def metadata(self) -> dict[str, str]:
        with self.operation_lock():
            with self._connect() as connection:
                rows = connection.execute("SELECT key, value FROM runtime_guard_delivery_meta").fetchall()
        return {str(row["key"]): str(row["value"] or "") for row in rows}

    def integrity_check(self, *, quick: bool = False) -> str:
        pragma = "quick_check" if quick else "integrity_check"
        with self.operation_lock():
            with self._connect() as connection:
                rows = connection.execute(f"PRAGMA {pragma}").fetchall()
        messages = [str(row[0] or "") for row in rows]
        return "ok" if messages == ["ok"] else "; ".join(messages)

    def statistics(self) -> dict[str, int | str]:
        with self.operation_lock():
            with self._connect() as connection:
                delivery_count = int(connection.execute("SELECT COUNT(*) FROM runtime_guard_deliveries").fetchone()[0])
                channel_count = int(
                    connection.execute("SELECT COUNT(*) FROM runtime_guard_delivery_channels").fetchone()[0]
                )
                page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
                free_pages = int(connection.execute("PRAGMA freelist_count").fetchone()[0])
                page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
                journal_mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0] or "")
        return {
            "delivery_count": delivery_count,
            "channel_count": channel_count,
            "page_count": page_count,
            "free_pages": free_pages,
            "page_size": page_size,
            "journal_mode": journal_mode,
        }

    def checkpoint(self, mode: str = "PASSIVE") -> tuple[int, int, int]:
        normalized_mode = str(mode or "PASSIVE").strip().upper()
        if normalized_mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            normalized_mode = "PASSIVE"
        with self.operation_lock():
            with self._connect() as connection:
                row = connection.execute(f"PRAGMA wal_checkpoint({normalized_mode})").fetchone()
        return tuple(int(value or 0) for value in row)

    def vacuum(self) -> None:
        with self.operation_lock():
            with self._connect() as connection:
                connection.execute("VACUUM")

    def backup_to(self, destination: Path) -> None:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.operation_lock():
            with self._connect() as source:
                with sqlite3.connect(
                    str(destination),
                    timeout=max(self.busy_timeout_ms / 1000.0, 0.001),
                ) as target:
                    source.backup(target)
                    target.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    target.execute("PRAGMA journal_mode = DELETE")

    def import_legacy(
        self,
        records: Iterable[RuntimeGuardNotificationDeliveryRecord],
        *,
        source_signature: str,
        history_limit: int,
    ) -> int:
        """Import one legacy JSON revision exactly once across all processes."""
        with self.operation_lock():
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT value FROM runtime_guard_delivery_meta
                    WHERE key = 'legacy_json_signature'
                    """
                ).fetchone()
                if row is not None and str(row["value"] or "") == source_signature:
                    connection.rollback()
                    return 0
                imported = 0
                for record in records:
                    imported += int(self._insert_on_connection(connection, record))
                self._prune(connection, history_limit)
                connection.execute(
                    """
                    INSERT INTO runtime_guard_delivery_meta(key, value)
                    VALUES ('legacy_json_signature', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (source_signature,),
                )
                connection.commit()
        return imported

    def list(
        self,
        *,
        event_id: str = "",
        status: str = "",
        channel: str = "",
        limit: int | None = None,
    ) -> list[RuntimeGuardNotificationDeliveryRecord]:
        clauses: list[str] = []
        parameters: list[object] = []
        if event_id:
            clauses.append("d.event_id = ?")
            parameters.append(event_id)
        if status:
            clauses.append("d.status = ?")
            parameters.append(status)
        if channel:
            clauses.append(
                """
                EXISTS (
                    SELECT 1 FROM runtime_guard_delivery_channels AS c
                    WHERE c.delivery_id = d.delivery_id AND c.channel = ?
                )
                """
            )
            parameters.append(channel)
        query = _SELECT_DELIVERY
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY d.completed_at DESC, d.sequence_no DESC"
        normalized_limit = max(int(limit or 0), 0)
        if normalized_limit:
            query += " LIMIT ?"
            parameters.append(normalized_limit)
        with self.operation_lock():
            with self._connect() as connection:
                rows = connection.execute(query, parameters).fetchall()
        return [_record_from_row(row) for row in rows]


__all__ = ["CURRENT_SCHEMA_VERSION", "RuntimeGuardDeliveryRepository"]
