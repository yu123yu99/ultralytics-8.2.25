import multiprocessing
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from yolov8.utils.ops_feature_hub_records_runtime import (
    RuntimeGuardNotificationDeliveryRecord,
)
from yolov8.utils import runtime_guard_delivery_store as delivery_store
from yolov8.utils import runtime_guard_delivery_maintenance as delivery_maintenance
from yolov8.utils.runtime_guard_delivery_maintenance import (
    StaleRuntimeGuardDeliveryPreviewError,
    list_runtime_guard_delivery_backups,
    list_runtime_guard_delivery_recovery_audits,
    maintain_runtime_guard_delivery_database,
    preview_runtime_guard_delivery_backup,
    restore_runtime_guard_delivery_backup,
)
from yolov8.utils.runtime_guard_delivery_sqlite import (
    CURRENT_SCHEMA_VERSION,
    RuntimeGuardDeliveryRepository,
    _INSERT_DELIVERY,
    _delivery_values,
)
from yolov8.utils.runtime_guard_delivery_lock import (
    runtime_guard_delivery_operation_lock,
)


_PROCESS_READY_TIMEOUT_SEC = 30.0


def _wait_for_process_ready(process, ready) -> None:
    if ready.wait(timeout=_PROCESS_READY_TIMEOUT_SEC):
        return
    exitcode = process.exitcode
    if process.is_alive():
        process.terminate()
        process.join(timeout=10.0)
    pytest.fail(
        "spawned process did not become ready within "
        f"{_PROCESS_READY_TIMEOUT_SEC:g}s (exitcode={exitcode})"
    )


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(**overrides):
    values = {
        "runtime_guard.notification_delivery_sqlite_busy_timeout_ms": 5000,
        "runtime_guard.notification_delivery_operation_lock_timeout_seconds": 5.0,
        "runtime_guard.notification_delivery_operation_lock_poll_seconds": 0.01,
        "runtime_guard.notification_delivery_restore_require_preview_token": True,
        "runtime_guard.notification_delivery_recovery_audit_history_limit": 20,
        "runtime_guard.notification_delivery_recovery_audit_filename": "delivery_recovery_audit.json",
        "runtime_guard.notification_delivery_integrity_check_on_startup": True,
        "runtime_guard.notification_delivery_auto_restore_enabled": True,
        "runtime_guard.notification_delivery_auto_backup_enabled": False,
        "runtime_guard.notification_delivery_backup_interval_minutes": 60.0,
        "runtime_guard.notification_delivery_backup_retention_count": 3,
        "runtime_guard.notification_delivery_backup_dirname": "delivery_backups",
        "runtime_guard.notification_delivery_checkpoint_interval_minutes": 15.0,
        "runtime_guard.notification_delivery_checkpoint_mode": "PASSIVE",
        "runtime_guard.notification_delivery_vacuum_min_reclaim_mb": 64.0,
        "runtime_guard.notification_delivery_vacuum_min_free_ratio": 0.25,
    }
    values.update(overrides)
    return _Config(values)


def _record(index: int):
    return RuntimeGuardNotificationDeliveryRecord(
        delivery_id=f"maintenance_{index}",
        event_id="guard_maintenance",
        attempt_number=index + 1,
        attempted_at=f"2026-07-10 10:{index:02d}:00",
        completed_at=f"2026-07-10 10:{index:02d}:01",
        latency_ms=100.0 + index,
        status="success",
        channels=["wxwork"],
        channel_results={"wxwork": True},
        channel_latency_ms={"wxwork": 80.0 + index},
        sla_ms=1000.0,
    )


def _uncommitted_writer(db_path: str, ready) -> None:
    connection = sqlite3.connect(db_path, timeout=5.0)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN IMMEDIATE")
    connection.execute(_INSERT_DELIVERY, _delivery_values(_record(99)))
    ready.set()
    time.sleep(60.0)


def _hold_delivery_operation_lock(db_path: str, ready) -> None:
    with runtime_guard_delivery_operation_lock(
        db_path,
        timeout_seconds=5.0,
        poll_seconds=0.01,
    ):
        ready.set()
        time.sleep(60.0)


def test_delivery_repository_migrates_schema_and_rejects_future_version(tmp_path):
    db_path = tmp_path / "schema.sqlite3"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE runtime_guard_delivery_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO runtime_guard_delivery_meta(key, value) VALUES ('schema_version', '0')")
    repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000)

    repository.initialize()

    assert repository.metadata_value("schema_version") == str(CURRENT_SCHEMA_VERSION)
    with sqlite3.connect(db_path) as connection:
        user_version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert user_version == CURRENT_SCHEMA_VERSION
    assert "runtime_guard_deliveries" in tables

    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA user_version = 0")
    repository.initialize()
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION

    repository.set_metadata("schema_version", CURRENT_SCHEMA_VERSION + 1)
    with pytest.raises(RuntimeError, match="高于当前程序支持版本"):
        repository.initialize()


def test_delivery_online_backup_checksum_retention_and_manual_restore(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    first = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    first_backup = Path(first["last_backup_path"])
    delivery_store.append_runtime_guard_notification_delivery(
        _record(1),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 1, 0),
    )

    restore_preview = preview_runtime_guard_delivery_backup(
        first_backup,
        project_root=tmp_path,
        config=config,
    )
    restored = restore_runtime_guard_delivery_backup(
        first_backup,
        project_root=tmp_path,
        config=config,
        preview_token=restore_preview["preview_token"],
        operator="测试操作员",
        now=datetime(2026, 7, 10, 10, 2, 0),
    )
    records = delivery_store.list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        config=config,
    )
    audits = list_runtime_guard_delivery_recovery_audits(
        project_root=tmp_path,
        config=config,
    )

    assert first["status"] == "healthy"
    assert first_backup.is_file()
    assert first_backup.with_suffix(".sqlite3.sha256").is_file()
    assert not Path(str(first_backup) + "-wal").exists()
    assert not Path(str(first_backup) + "-shm").exists()
    with sqlite3.connect(first_backup) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert restored["status"] == "recovered"
    assert restored["integrity"] == "ok"
    assert Path(restored["safety_backup_path"]).is_file()
    assert restored["last_backup_path"] == restored["safety_backup_path"]
    assert [record.delivery_id for record in records] == ["maintenance_0"]
    assert restored["audit_id"] == audits[0]["audit_id"]
    assert audits[0]["status"] == "success"
    assert audits[0]["operator"] == "测试操作员"
    assert audits[0]["before_count"] == 2
    assert audits[0]["after_count"] == 1
    assert audits[0]["safety_backup_path"] == restored["safety_backup_path"]


def test_delivery_backup_list_and_preview_report_exact_restore_impact(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    delivery_store.append_runtime_guard_notification_delivery(
        _record(1),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )

    backups = list_runtime_guard_delivery_backups(
        project_root=tmp_path,
        config=config,
    )
    preview = preview_runtime_guard_delivery_backup(
        backup_result["last_backup_path"],
        project_root=tmp_path,
        config=config,
    )

    assert len(backups) == 1
    assert backups[0]["validation_status"] == "valid"
    assert backups[0]["checksum_status"] == "verified"
    assert backups[0]["schema_version"] == CURRENT_SCHEMA_VERSION
    assert backups[0]["delivery_count"] == 1
    assert "delivery_ids" not in backups[0]
    assert preview["status"] == "ready"
    assert preview["impact"] == {
        "retained_count": 1,
        "removed_count": 1,
        "restored_count": 0,
        "current_count": 2,
        "backup_count": 1,
    }


def test_future_schema_backup_is_blocked_without_replacing_current_database(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    backup_path = Path(backup_result["last_backup_path"])
    with sqlite3.connect(backup_path) as connection:
        connection.execute(
            "UPDATE runtime_guard_delivery_meta SET value = ? WHERE key = 'schema_version'",
            (str(CURRENT_SCHEMA_VERSION + 1),),
        )
        connection.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
    backup_path.with_suffix(".sqlite3.sha256").unlink()
    db_path = delivery_store._runtime_guard_delivery_db_path(tmp_path, config=config)
    original_bytes = db_path.read_bytes()

    preview = preview_runtime_guard_delivery_backup(
        backup_path,
        project_root=tmp_path,
        config=config,
    )

    assert preview["status"] == "blocked"
    assert "Schema" in preview["error"]
    with pytest.raises(ValueError, match="Schema"):
        restore_runtime_guard_delivery_backup(
            backup_path,
            project_root=tmp_path,
            config=config,
            preview_token=preview["preview_token"],
        )
    assert db_path.read_bytes() == original_bytes


def test_restore_rejects_preview_after_new_delivery_and_audits_block(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    preview = preview_runtime_guard_delivery_backup(
        backup_result["last_backup_path"],
        project_root=tmp_path,
        config=config,
    )
    delivery_store.append_runtime_guard_notification_delivery(
        _record(1),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )

    with pytest.raises(StaleRuntimeGuardDeliveryPreviewError, match="预览后变化"):
        restore_runtime_guard_delivery_backup(
            backup_result["last_backup_path"],
            project_root=tmp_path,
            config=config,
            preview_token=preview["preview_token"],
            operator="竞态测试员",
        )

    records = delivery_store.list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        config=config,
    )
    audits = list_runtime_guard_delivery_recovery_audits(
        project_root=tmp_path,
        config=config,
    )
    assert [record.delivery_id for record in records] == [
        "maintenance_1",
        "maintenance_0",
    ]
    assert audits[0]["status"] == "blocked"
    assert audits[0]["operator"] == "竞态测试员"
    assert "重新预览" in audits[0]["error"]
    assert audits[0]["provided_preview_token"] == preview["preview_token"]
    assert audits[0]["actual_preview_token"] != preview["preview_token"]


def test_restore_requires_preview_and_limits_recovery_audit_history(tmp_path):
    config = _config(
        **{
            "runtime_guard.notification_delivery_recovery_audit_history_limit": 2,
        }
    )
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )

    for index in range(3):
        with pytest.raises(
            StaleRuntimeGuardDeliveryPreviewError,
            match="必须先生成有效预览",
        ):
            restore_runtime_guard_delivery_backup(
                backup_result["last_backup_path"],
                project_root=tmp_path,
                config=config,
                operator=f"操作员-{index}",
            )

    audits = list_runtime_guard_delivery_recovery_audits(
        project_root=tmp_path,
        config=config,
    )
    assert len(audits) == 2
    assert [item["operator"] for item in audits] == ["操作员-2", "操作员-1"]
    assert all(item["status"] == "blocked" for item in audits)


def test_delivery_backup_retention_keeps_configured_newest_files(tmp_path):
    config = _config(**{"runtime_guard.notification_delivery_backup_retention_count": 2})
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    start = datetime(2026, 7, 10, 10, 0, 0)
    for index in range(3):
        maintain_runtime_guard_delivery_database(
            project_root=tmp_path,
            config=config,
            force_backup=True,
            now=start + timedelta(minutes=index),
        )
    backup_dir = tmp_path / "runs" / "ops_center" / "delivery_backups"

    backups = sorted(backup_dir.glob("*.sqlite3"))
    checksums = sorted(backup_dir.glob("*.sha256"))
    assert len(backups) == 2
    assert len(checksums) == 2
    assert "100100" in backups[0].name
    assert "100200" in backups[1].name


def test_delivery_store_quarantines_corruption_and_auto_restores_backup(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    maintenance = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    db_path = delivery_store._runtime_guard_delivery_db_path(
        tmp_path,
        config=config,
    )
    repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000)
    repository.checkpoint("TRUNCATE")
    db_path.write_bytes(b"not a sqlite database")
    delivery_store._INITIALIZED_DATABASES.discard(db_path.resolve())

    records = delivery_store.list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        config=config,
    )
    restored_repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000)
    quarantine_path = restored_repository.metadata_value("last_quarantine_path")

    assert maintenance["last_backup_path"]
    assert [record.delivery_id for record in records] == ["maintenance_0"]
    assert restored_repository.integrity_check(quick=False) == "ok"
    assert restored_repository.metadata_value("last_recovery_action") == "restored"
    assert Path(quarantine_path).is_file()


def test_manual_restore_replaces_corrupt_database_and_preserves_quarantine(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    db_path = delivery_store._runtime_guard_delivery_db_path(tmp_path, config=config)
    RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000).checkpoint("TRUNCATE")
    db_path.write_bytes(b"corrupt current database")

    restore_preview = preview_runtime_guard_delivery_backup(
        backup_result["last_backup_path"],
        project_root=tmp_path,
        config=config,
    )
    restored = restore_runtime_guard_delivery_backup(
        backup_result["last_backup_path"],
        project_root=tmp_path,
        config=config,
        preview_token=restore_preview["preview_token"],
        now=datetime(2026, 7, 10, 10, 1, 0),
    )
    repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000)

    assert restored["status"] == "recovered"
    assert [record.delivery_id for record in repository.list()] == ["maintenance_0"]
    assert Path(restored["quarantine_path"]).read_bytes() == b"corrupt current database"
    assert restored["last_recovery_action"] == "manual_restore"
    assert restored["last_recovery_at"] == "2026-07-10 10:01:00"
    assert restored["safety_backup_path"] == ""


def test_auto_restore_skips_backup_with_unreadable_checksum_and_rebuilds(tmp_path):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    backup_path = Path(backup_result["last_backup_path"])
    backup_path.with_suffix(".sqlite3.sha256").write_text("", encoding="ascii")
    db_path = delivery_store._runtime_guard_delivery_db_path(tmp_path, config=config)
    RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000).checkpoint("TRUNCATE")
    db_path.write_bytes(b"corrupt current database")

    result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 1, 0),
    )
    repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=1000)

    assert result["status"] == "error"
    assert result["integrity"] == "ok"
    assert "quarantined" in result["actions"]
    assert repository.list() == []
    assert repository.metadata_value("last_recovery_error")


def test_delivery_backup_publish_failure_removes_partial_backup(
    tmp_path,
    monkeypatch,
):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    real_replace = delivery_maintenance.os.replace

    def fail_checksum_publish(source, destination):
        if str(source).endswith(".sha256.tmp"):
            raise OSError("checksum disk full")
        return real_replace(source, destination)

    monkeypatch.setattr(delivery_maintenance.os, "replace", fail_checksum_publish)

    result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    backup_dir = tmp_path / "runs" / "ops_center" / "delivery_backups"
    records = delivery_store.list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        config=config,
    )

    assert result["status"] == "error"
    assert "checksum disk full" in result["error"]
    assert list(backup_dir.glob("runtime_guard_delivery_*")) == []
    assert [record.delivery_id for record in records] == ["maintenance_0"]


def test_delivery_maintenance_preserves_database_when_backup_disk_is_full(
    tmp_path,
    monkeypatch,
):
    config = _config()
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    monkeypatch.setattr(
        RuntimeGuardDeliveryRepository,
        "backup_to",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
    )
    records = delivery_store.list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        config=config,
    )

    assert result["status"] == "error"
    assert "disk full" in result["error"]
    assert [record.delivery_id for record in records] == ["maintenance_0"]


def test_delivery_maintenance_checkpoint_and_forced_vacuum(tmp_path):
    config = _config()
    for index in range(10):
        delivery_store.append_runtime_guard_notification_delivery(
            _record(index),
            project_root=tmp_path,
            history_limit=5,
            config=config,
        )

    result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_vacuum=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )

    assert result["status"] == "healthy"
    assert "checkpoint" in result["actions"]
    assert "vacuum" in result["actions"]
    assert result["last_checkpoint_at"] == "2026-07-10 10:00:00"
    assert result["last_vacuum_at"] == "2026-07-10 10:00:00"
    assert result["delivery_count"] == 5


def test_delivery_database_survives_process_termination_before_commit(tmp_path):
    db_path = tmp_path / "power_loss.sqlite3"
    repository = RuntimeGuardDeliveryRepository(db_path, busy_timeout_ms=5000)
    repository.initialize()
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(target=_uncommitted_writer, args=(str(db_path), ready))
    process.start()
    _wait_for_process_ready(process, ready)

    process.terminate()
    process.join(timeout=10.0)

    assert process.exitcode is not None
    assert repository.integrity_check(quick=False) == "ok"
    assert repository.list() == []


def test_delivery_operation_lock_times_out_and_recovers_after_process_crash(tmp_path):
    db_path = tmp_path / "operation_gate.sqlite3"
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(
        target=_hold_delivery_operation_lock,
        args=(str(db_path), ready),
    )
    process.start()
    _wait_for_process_ready(process, ready)

    with pytest.raises(TimeoutError, match="操作锁超时"):
        with runtime_guard_delivery_operation_lock(
            db_path,
            timeout_seconds=0.2,
            poll_seconds=0.01,
        ):
            pass

    process.terminate()
    process.join(timeout=10.0)
    assert process.exitcode is not None

    with runtime_guard_delivery_operation_lock(
        db_path,
        timeout_seconds=2.0,
        poll_seconds=0.01,
    ):
        with runtime_guard_delivery_operation_lock(
            db_path,
            timeout_seconds=2.0,
            poll_seconds=0.01,
        ):
            assert True


def test_delivery_store_write_gate_rejects_during_restore_lock_and_recovers(
    tmp_path,
):
    config = _config(
        **{
            "runtime_guard.notification_delivery_operation_lock_timeout_seconds": 0.2,
        }
    )
    db_path = delivery_store._runtime_guard_delivery_db_path(tmp_path, config=config)
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(
        target=_hold_delivery_operation_lock,
        args=(str(db_path), ready),
    )
    process.start()
    _wait_for_process_ready(process, ready)

    with pytest.raises(TimeoutError, match="操作锁超时"):
        delivery_store.append_runtime_guard_notification_delivery(
            _record(0),
            project_root=tmp_path,
            history_limit=100,
            config=config,
        )

    process.terminate()
    process.join(timeout=10.0)
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    assert [
        record.delivery_id
        for record in delivery_store.list_runtime_guard_notification_deliveries(
            project_root=tmp_path,
            config=config,
        )
    ] == ["maintenance_0"]


def test_restore_lock_timeout_is_blocked_and_audited(tmp_path):
    config = _config(
        **{
            "runtime_guard.notification_delivery_operation_lock_timeout_seconds": 0.2,
        }
    )
    delivery_store.append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=100,
        config=config,
    )
    backup_result = maintain_runtime_guard_delivery_database(
        project_root=tmp_path,
        config=config,
        force_backup=True,
        now=datetime(2026, 7, 10, 10, 0, 0),
    )
    preview = preview_runtime_guard_delivery_backup(
        backup_result["last_backup_path"],
        project_root=tmp_path,
        config=config,
    )
    db_path = delivery_store._runtime_guard_delivery_db_path(tmp_path, config=config)
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(
        target=_hold_delivery_operation_lock,
        args=(str(db_path), ready),
    )
    process.start()
    _wait_for_process_ready(process, ready)

    with pytest.raises(TimeoutError, match="操作锁超时"):
        restore_runtime_guard_delivery_backup(
            backup_result["last_backup_path"],
            project_root=tmp_path,
            config=config,
            preview_token=preview["preview_token"],
            operator="锁超时测试员",
        )

    process.terminate()
    process.join(timeout=10.0)
    audits = list_runtime_guard_delivery_recovery_audits(
        project_root=tmp_path,
        config=config,
    )
    assert audits[0]["status"] == "blocked"
    assert audits[0]["operator"] == "锁超时测试员"
    assert "操作锁超时" in audits[0]["error"]
