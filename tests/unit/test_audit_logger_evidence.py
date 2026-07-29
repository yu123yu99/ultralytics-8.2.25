import sqlite3
import threading
import time
import queue

import pytest

from yolov8.apps.audit_logger import (
    AlertLogRecord,
    AuditLogger,
    DetectionStatsRecord,
    ProtocolOpRecord,
)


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
            "audit.write_retry_attempts": 4,
            "audit.write_retry_initial_delay_sec": 0.01,
            "audit.write_retry_backoff": 1.5,
            "audit.write_retry_max_delay_sec": 0.05,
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


def test_alert_queries_apply_requested_limit_and_exact_id_lookup(
    tmp_path,
) -> None:
    audit = AuditLogger(
        db_path=str(tmp_path / "alert-query.db"),
        cfg=DictConfig(),
    )
    committed_ids = []
    committed = threading.Event()

    def on_persisted(alert_id, _record_value):
        committed_ids.append(alert_id)
        if len(committed_ids) == 3:
            committed.set()

    for index in range(3):
        assert audit.log_alert(
            _record(index),
            on_persisted=on_persisted,
        )
    assert committed.wait(2.0)

    rows = audit.query_alerts(
        time.time() - 10,
        time.time() + 10,
        limit=2,
    )
    exact = audit.query_alert_by_id(committed_ids[0])

    assert len(rows) == 2
    assert exact is not None
    assert exact["id"] == committed_ids[0]
    assert audit.query_alert_by_id(999999) is None
    with pytest.raises(ValueError, match="positive integer"):
        audit.query_alerts(0, time.time(), limit=0)
    assert audit.close()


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


def test_detection_queue_saturation_is_counted_and_reported(tmp_path, caplog) -> None:
    audit = AuditLogger(db_path=str(tmp_path / "drops.db"), cfg=DictConfig())
    audit._running = False
    audit._writer_thread.join(timeout=2.0)
    audit._queue = queue.Queue(maxsize=1)
    audit._queue.put_nowait(("occupied", object()))
    record = DetectionStatsRecord(
        ts=time.time(),
        frame_id=1,
        total_objects=0,
        class_summary="{}",
        inference_ms=1.0,
    )

    with caplog.at_level("WARNING"):
        audit.log_detection(record)

    assert audit._dropped_detection_records == 1
    assert "dropped records=1" in caplog.text
    audit._queue.get_nowait()
    assert audit.close()


def test_alert_persistence_failure_invokes_failure_callback(tmp_path) -> None:
    audit = AuditLogger(
        db_path=str(tmp_path / "failed-write.db"),
        cfg=DictConfig({"audit.batch_size": 1}),
    )
    failed = threading.Event()
    failures = []
    record = _record(1)
    record.rule_id = None

    assert audit.log_alert(
        record,
        on_failed=lambda failed_record, error: (
            failures.append((failed_record, error)),
            failed.set(),
        ),
    )

    assert failed.wait(2.0)
    assert failures[0][0] is record
    assert "NOT NULL" in failures[0][1]
    assert audit.query_alerts(time.time() - 10, time.time() + 10) == []
    assert audit.close()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("audit.sqlite_timeout_sec", 0),
        ("audit.queue_get_timeout_sec", 0),
        ("audit.batch_size", 0),
        ("audit.flush_interval_sec", 0),
        ("audit.writer_join_timeout_sec", 0),
        ("audit.queue_maxsize", 0),
        ("audit.alert_enqueue_timeout_sec", -0.1),
        ("audit.clip_error_max_chars", 0),
        ("audit.write_retry_attempts", -1),
        ("audit.write_retry_initial_delay_sec", -0.1),
        ("audit.write_retry_backoff", 0.9),
        ("audit.write_retry_max_delay_sec", 0),
        ("audit.alert_query_limit", 0),
        ("audit.detection_query_limit", 0),
        ("audit.protocol_query_limit", 0),
        ("audit.ops_query_limit", 0),
    ],
)
def test_audit_logger_rejects_invalid_runtime_config(tmp_path, key, value) -> None:
    with pytest.raises(ValueError, match=key):
        AuditLogger(
            db_path=str(tmp_path / "invalid.db"),
            cfg=DictConfig({key: value}),
        )


def test_all_async_record_types_report_queue_acceptance_and_delivery_stats(tmp_path) -> None:
    audit = AuditLogger(
        db_path=str(tmp_path / "all-records.db"),
        cfg=DictConfig({"audit.batch_size": 3}),
    )
    now = time.time()

    assert audit.log_detection(
        DetectionStatsRecord(now, 1, 2, '{"person": 2}', 3.5)
    ) is True
    assert audit.log_protocol(
        ProtocolOpRecord(now, "mqtt", "publish", "factory/line", "{}", True)
    ) is True
    assert audit.log_ops_event("model_switch", {"model": "best.pt"}) is True

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        stats = audit.get_delivery_stats()
        if stats["persisted_records"] == 3:
            break
        time.sleep(0.01)

    assert stats["accepted_by_kind"] == {
        "alert": 0,
        "detection": 1,
        "protocol": 1,
        "ops": 1,
    }
    assert stats["persisted_by_kind"] == {
        "alert": 0,
        "detection": 1,
        "protocol": 1,
        "ops": 1,
    }
    assert stats["failed_records"] == 0
    assert stats["dropped_records"] == 0
    assert audit.close()


def test_transient_sqlite_lock_is_retried_until_alert_commits(tmp_path) -> None:
    db_path = tmp_path / "locked.db"
    audit = AuditLogger(
        db_path=str(db_path),
        cfg=DictConfig(
            {
                "audit.sqlite_timeout_sec": 0.01,
                "audit.batch_size": 1,
                "audit.write_retry_attempts": 20,
                "audit.write_retry_initial_delay_sec": 0.01,
                "audit.write_retry_backoff": 1.0,
                "audit.write_retry_max_delay_sec": 0.01,
            }
        ),
    )
    persisted = threading.Event()
    failed = threading.Event()
    blocker = sqlite3.connect(db_path, timeout=0.1)
    blocker.execute("BEGIN EXCLUSIVE")

    try:
        assert audit.log_alert(
            _record(7),
            on_persisted=lambda *_: persisted.set(),
            on_failed=lambda *_: failed.set(),
        )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if audit.get_delivery_stats()["retry_attempts"] > 0:
                break
            time.sleep(0.01)
        assert audit.get_delivery_stats()["retry_attempts"] > 0
    finally:
        blocker.rollback()
        blocker.close()

    assert persisted.wait(2.0)
    assert not failed.is_set()
    stats = audit.get_delivery_stats()
    assert stats["persisted_by_kind"]["alert"] == 1
    assert stats["failed_by_kind"]["alert"] == 0
    assert audit.close()


def test_permanent_record_failure_is_isolated_from_valid_batch_peer(tmp_path) -> None:
    audit = AuditLogger(
        db_path=str(tmp_path / "permanent-failure.db"),
        cfg=DictConfig({"audit.batch_size": 2, "audit.write_retry_attempts": 0}),
    )
    bad_alert = _record(3)
    bad_alert.rule_id = None

    assert audit.log_alert(bad_alert)
    assert audit.log_detection(DetectionStatsRecord(time.time(), 2, 0, "{}", 1.0))

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        stats = audit.get_delivery_stats()
        if stats["failed_records"] == 1 and stats["persisted_records"] == 1:
            break
        time.sleep(0.01)

    assert stats["failed_by_kind"]["alert"] == 1
    assert stats["failed_by_kind"]["detection"] == 0
    assert stats["persisted_by_kind"]["detection"] == 1
    assert audit.close()


def test_singleton_rebuilds_after_close_and_rejects_live_path_change(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(AuditLogger, "_instance", None)
    first = AuditLogger.instance(
        db_path=str(tmp_path / "first.db"),
        cfg=DictConfig(),
    )
    try:
        with pytest.raises(RuntimeError, match="configuration"):
            AuditLogger.instance(
                db_path=str(tmp_path / "second.db"),
                cfg=DictConfig(),
            )
        assert first.close()
        second = AuditLogger.instance(
            db_path=str(tmp_path / "second.db"),
            cfg=DictConfig(),
        )
        assert second is not first
        assert second.log_alert(_record(8))
        assert second.close()
    finally:
        current = AuditLogger._instance
        if current is not None:
            current.close()
        monkeypatch.setattr(AuditLogger, "_instance", None)


def test_writer_start_failure_rejects_new_records_and_fails_accepted_queue(
    tmp_path, monkeypatch
) -> None:
    real_connect = sqlite3.connect
    writer_started = threading.Event()
    release_writer = threading.Event()

    def controlled_connect(*args, **kwargs):
        if threading.current_thread().name == "AuditLogWriter":
            writer_started.set()
            release_writer.wait(2.0)
            raise sqlite3.OperationalError("simulated writer startup failure")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", controlled_connect)
    audit = AuditLogger(
        db_path=str(tmp_path / "writer-start.db"),
        cfg=DictConfig(),
    )
    failed = threading.Event()
    try:
        assert writer_started.wait(1.0)
        assert audit.log_alert(_record(10), on_failed=lambda *_: failed.set())
        release_writer.set()
        assert failed.wait(2.0)

        stats = audit.get_delivery_stats()
        assert stats["writer_failures"] == 1
        assert stats["accepted_by_kind"]["alert"] == 1
        assert stats["failed_by_kind"]["alert"] == 1
        assert stats["queue_depth"] == 0
        assert audit.log_alert(_record(11)) is False
    finally:
        release_writer.set()
        assert audit.close()


def test_concurrent_writers_preserve_ops_hash_chain(tmp_path) -> None:
    db_path = tmp_path / "concurrent-ledger.db"
    cfg = DictConfig(
        {
            "audit.sqlite_timeout_sec": 0.05,
            "audit.batch_size": 1,
            "audit.write_retry_attempts": 20,
            "audit.write_retry_initial_delay_sec": 0.005,
            "audit.write_retry_backoff": 1.0,
            "audit.write_retry_max_delay_sec": 0.005,
        }
    )
    first = AuditLogger(db_path=str(db_path), cfg=cfg)
    second = AuditLogger(db_path=str(db_path), cfg=cfg)
    accepted = []
    accepted_lock = threading.Lock()
    barrier = threading.Barrier(2)

    def write_events(audit, prefix):
        barrier.wait()
        results = [
            audit.log_ops_event("concurrent", {"id": f"{prefix}-{index}"})
            for index in range(20)
        ]
        with accepted_lock:
            accepted.extend(results)

    threads = [
        threading.Thread(target=write_events, args=(first, "a")),
        threading.Thread(target=write_events, args=(second, "b")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3.0)

    assert all(not thread.is_alive() for thread in threads)
    assert accepted == [True] * 40
    assert first.close()
    assert second.close()

    verifier = AuditLogger(db_path=str(db_path), cfg=cfg)
    try:
        assert len(verifier.query_ops_events(0, time.time() + 1)) == 40
        assert verifier.verify_ledger_integrity() is True
    finally:
        assert verifier.close()
