import json
import multiprocessing
import sqlite3
import threading
from dataclasses import asdict
import pytest

from yolov8.utils.ops_feature_hub_records_runtime import (
    RuntimeGuardNotificationDeliveryRecord,
)
from yolov8.utils.runtime_guard_delivery_store import (
    _runtime_guard_delivery_db_path,
    _runtime_guard_delivery_path,
    append_runtime_guard_notification_delivery,
    list_runtime_guard_notification_deliveries,
)
from yolov8.utils import runtime_guard_delivery_sqlite as sqlite_store


class _Config:
    def __init__(self, values):
        self._values = dict(values)

    def get(self, key, default=None):
        return self._values.get(key, default)


def _record(index: int, *, event_id: str = "guard_sqlite", channel: str = "wxwork"):
    succeeded = index % 2 == 0
    return RuntimeGuardNotificationDeliveryRecord(
        delivery_id=f"delivery_{index}",
        event_id=event_id,
        attempt_number=index + 1,
        attempted_at=f"2026-07-10 10:{index:02d}:00",
        completed_at=f"2026-07-10 10:{index:02d}:01",
        latency_ms=100.0 + index,
        status="success" if succeeded else "failed",
        channels=[channel],
        channel_results={channel: succeeded},
        channel_latency_ms={channel: 80.0 + index},
        failed_channels=[] if succeeded else [channel],
        sla_ms=1000.0,
        sla_breached=False,
        error="" if succeeded else "simulated failure",
    )


def _process_writer(project_root: str, start: int, count: int) -> None:
    for index in range(start, start + count):
        append_runtime_guard_notification_delivery(
            _record(index, event_id="guard_multiprocess"),
            project_root=project_root,
            history_limit=1000,
        )


def test_delivery_store_migrates_legacy_json_incrementally_and_keeps_source(tmp_path):
    legacy_path = _runtime_guard_delivery_path(tmp_path)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "deliveries": [
                    {**asdict(_record(1)), "future_field": "ignored"},
                    asdict(_record(0)),
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    migrated = list_runtime_guard_notification_deliveries(project_root=tmp_path)
    db_path = _runtime_guard_delivery_db_path(tmp_path)

    assert legacy_path.is_file()
    assert db_path.is_file()
    assert [record.delivery_id for record in migrated] == ["delivery_1", "delivery_0"]
    assert migrated[0].channel_latency_ms == {"wxwork": 81.0}

    legacy_path.write_text(
        json.dumps(
            {
                "deliveries": [
                    asdict(_record(2)),
                    asdict(_record(1)),
                    asdict(_record(0)),
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    remigrated = list_runtime_guard_notification_deliveries(project_root=tmp_path)

    assert [record.delivery_id for record in remigrated] == [
        "delivery_2",
        "delivery_1",
        "delivery_0",
    ]


def test_delivery_store_has_query_indexes_and_sanitizes_database_filename(tmp_path):
    config = _Config(
        {
            "runtime_guard.notification_delivery_db_filename": "../custom_delivery.sqlite3",
            "runtime_guard.notification_delivery_sqlite_busy_timeout_ms": 2500,
        }
    )
    append_runtime_guard_notification_delivery(
        _record(0),
        project_root=tmp_path,
        history_limit=10,
        config=config,
    )
    db_path = _runtime_guard_delivery_db_path(tmp_path, config=config)

    assert db_path.name == "custom_delivery.sqlite3"
    assert db_path.parent == tmp_path / "runs" / "ops_center"
    with sqlite3.connect(db_path) as connection:
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]

    assert journal_mode.lower() == "wal"
    assert {
        "idx_runtime_guard_delivery_completed",
        "idx_runtime_guard_delivery_event_completed",
        "idx_runtime_guard_delivery_status_completed",
        "idx_runtime_guard_delivery_channel",
        "idx_runtime_guard_delivery_channel_latency",
    }.issubset(indexes)


def test_delivery_store_retention_filtering_and_duplicate_idempotency(tmp_path):
    for index in range(6):
        append_runtime_guard_notification_delivery(
            _record(
                index,
                event_id="guard_even" if index % 2 == 0 else "guard_odd",
                channel="wxwork" if index < 4 else "dingtalk",
            ),
            project_root=tmp_path,
            history_limit=3,
        )
    append_runtime_guard_notification_delivery(
        _record(5, event_id="guard_odd", channel="dingtalk"),
        project_root=tmp_path,
        history_limit=3,
    )

    retained = list_runtime_guard_notification_deliveries(project_root=tmp_path)
    dingtalk = list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        channel="dingtalk",
    )
    failed = list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        status="failed",
    )
    db_path = _runtime_guard_delivery_db_path(tmp_path)
    with sqlite3.connect(db_path) as connection:
        child_count = connection.execute(
            "SELECT COUNT(*) FROM runtime_guard_delivery_channels"
        ).fetchone()[0]

    assert [record.delivery_id for record in retained] == [
        "delivery_5",
        "delivery_4",
        "delivery_3",
    ]
    assert [record.delivery_id for record in dingtalk] == ["delivery_5", "delivery_4"]
    assert [record.delivery_id for record in failed] == ["delivery_5", "delivery_3"]
    assert child_count == 3


def test_delivery_store_accepts_concurrent_thread_writers(tmp_path):
    errors = []

    def write(index: int) -> None:
        try:
            append_runtime_guard_notification_delivery(
                _record(index, event_id="guard_threads"),
                project_root=tmp_path,
                history_limit=100,
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(index,)) for index in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    persisted = list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        event_id="guard_threads",
    )
    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert len(persisted) == 32


def test_delivery_store_accepts_concurrent_process_writers(tmp_path):
    process_count = 3
    records_per_process = 8
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_process_writer,
            args=(str(tmp_path), process_index * records_per_process, records_per_process),
        )
        for process_index in range(process_count)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30.0)

    persisted = list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        event_id="guard_multiprocess",
    )
    assert all(process.exitcode == 0 for process in processes)
    assert len(persisted) == process_count * records_per_process
    assert len({record.delivery_id for record in persisted}) == len(persisted)


def test_delivery_repository_rolls_back_parent_when_channel_write_fails(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "delivery_atomic.sqlite3"
    repository = sqlite_store.RuntimeGuardDeliveryRepository(
        db_path,
        busy_timeout_ms=1000,
    )
    repository.initialize()
    monkeypatch.setattr(
        sqlite_store,
        "_delivery_channels",
        lambda _record: (_ for _ in ()).throw(RuntimeError("channel write failed")),
    )

    with pytest.raises(RuntimeError, match="channel write failed"):
        repository.insert(_record(0), history_limit=10)

    with sqlite3.connect(db_path) as connection:
        parent_count = connection.execute(
            "SELECT COUNT(*) FROM runtime_guard_deliveries"
        ).fetchone()[0]
    assert parent_count == 0
