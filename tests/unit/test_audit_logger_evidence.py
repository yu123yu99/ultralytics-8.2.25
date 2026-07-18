import sqlite3
import threading
import time

from yolov8.apps.audit_logger import AlertLogRecord, AuditLogger


class DictConfig:
    def __init__(self, values=None):
        self.values = {
            "audit.sqlite_timeout_sec": 2.0,
            "audit.queue_get_timeout_sec": 0.01,
            "audit.batch_size": 4,
            "audit.flush_interval_sec": 0.01,
            "audit.writer_join_timeout_sec": 2.0,
            "audit.queue_maxsize": 256,
            "audit.alert_enqueue_timeout_sec": 0.2,
            "audit.clip_error_max_chars": 20,
        }
        self.values.update(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _record(index):
    return AlertLogRecord(
        rule_id=f"rule-{index}",
        rule_name=f"Rule {index}",
        triggered_at=time.time() + index / 1000,
        matched_count=index + 1,
        matched_classes="[]",
        actions_executed="[]",
        camera_id=index % 4,
        clip_status="pending",
    )


def test_concurrent_alert_callbacks_receive_their_exact_committed_row(tmp_path) -> None:
    total = 32
    audit = AuditLogger(db_path=str(tmp_path / "audit.db"), cfg=DictConfig())
    callbacks = []
    callback_lock = threading.Lock()
    all_persisted = threading.Event()
    accepted = []

    def on_persisted(alert_id, record):
        with callback_lock:
            callbacks.append((alert_id, record.rule_id, record.camera_id))
            if len(callbacks) == total:
                all_persisted.set()

    threads = []
    for index in range(total):
        thread = threading.Thread(
            target=lambda item=index: accepted.append(
                audit.log_alert(_record(item), on_persisted=on_persisted)
            )
        )
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()

    assert all(accepted)
    assert all_persisted.wait(3.0)
    rows = audit.query_alerts(time.time() - 10, time.time() + 10)
    rows_by_id = {row["id"]: row for row in rows}

    assert len(rows_by_id) == total
    assert len({alert_id for alert_id, _, _ in callbacks}) == total
    for alert_id, rule_id, camera_id in callbacks:
        assert rows_by_id[alert_id]["rule_id"] == rule_id
        assert rows_by_id[alert_id]["camera_id"] == camera_id
    assert audit.close()
    assert not audit.log_alert(_record(99))


def test_audit_schema_migrates_existing_alert_table_and_patch_checks_row(tmp_path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE alert_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_id TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                triggered_at REAL NOT NULL,
                matched_count INTEGER NOT NULL DEFAULT 0,
                matched_classes TEXT NOT NULL DEFAULT '[]',
                actions_executed TEXT NOT NULL DEFAULT '[]',
                modbus_addr INTEGER,
                mqtt_topic TEXT,
                clip_path TEXT
            )"""
        )
        conn.execute(
            """INSERT INTO alert_events
               (rule_id, rule_name, triggered_at, matched_count,
                matched_classes, actions_executed, clip_path)
               VALUES ('legacy', 'Legacy', 1.0, 1, '[]', '[]', 'legacy.mp4')"""
        )

    audit = AuditLogger(db_path=str(db_path), cfg=DictConfig())
    assert audit.patch_clip_path(9999, "missing.mp4") is False
    assert audit.patch_clip_error(9999, "x" * 100) is False
    assert audit.close()

    with sqlite3.connect(db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(alert_events)")}
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(alert_events)")}
        migrated_status = conn.execute(
            "SELECT clip_status FROM alert_events WHERE rule_id = 'legacy'"
        ).fetchone()[0]
    assert {"clip_path", "camera_id", "clip_status", "clip_error"} <= columns
    assert "idx_alert_camera" in indexes
    assert migrated_status == "ready"


def test_audit_logger_accepts_nested_dictionary_config(tmp_path) -> None:
    audit = AuditLogger(
        db_path=str(tmp_path / "nested.db"),
        cfg={
            "audit": {
                "sqlite_timeout_sec": 1.5,
                "queue_get_timeout_sec": 0.01,
                "batch_size": 2,
                "flush_interval_sec": 0.01,
                "writer_join_timeout_sec": 1.0,
                "queue_maxsize": 7,
                "alert_enqueue_timeout_sec": 0.1,
                "clip_error_max_chars": 50,
            }
        },
    )

    assert audit._sqlite_timeout_sec == 1.5
    assert audit._queue.maxsize == 7
    assert audit._clip_error_max_chars == 50
    assert audit.close()
