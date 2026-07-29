import pytest

import json
from pathlib import Path

from yolov8.utils.common.event_bus import (
    SystemEvent,
    _persistent_event_logger,
    _resolve_event_bus_workers,
)
from yolov8.apps.audit_logger import AuditLogger


class _EventBusConfig:
    def __init__(self, workers):
        self.workers = workers

    def get(self, key, default=None):
        return self.workers if key == "event_bus.workers" else default


def test_event_bus_workers_use_config_and_environment_override(monkeypatch):
    monkeypatch.delenv("YOLO_EVENTBUS_WORKERS", raising=False)
    assert _resolve_event_bus_workers(_EventBusConfig(3)) == 3

    monkeypatch.setenv("YOLO_EVENTBUS_WORKERS", "5")
    assert _resolve_event_bus_workers(_EventBusConfig(3)) == 5


@pytest.mark.parametrize("workers", [0, -1, "invalid", None])
def test_event_bus_workers_reject_invalid_values(monkeypatch, workers):
    monkeypatch.delenv("YOLO_EVENTBUS_WORKERS", raising=False)
    with pytest.raises(ValueError, match="正整数"):
        _resolve_event_bus_workers(_EventBusConfig(workers))


def test_persistent_event_logger_uses_configured_env_path(monkeypatch, tmp_path):
    log_file = tmp_path / "runtime" / "events.jsonl"
    monkeypatch.setenv("YOLO_EVENTBUS_LOG_FILE", str(log_file))

    _persistent_event_logger(
        SystemEvent(
            topic="TEST_EVENT",
            payload={"task_id": "task-001", "message": "测试事件"},
            sender="pytest",
        )
    )

    text = log_file.read_text(encoding="utf-8")
    assert "TEST_EVENT" in text
    assert "测试事件" in text


def test_persistent_event_logger_preserves_event_with_non_json_leaf(monkeypatch, tmp_path):
    log_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("YOLO_EVENTBUS_LOG_FILE", str(log_file))

    _persistent_event_logger(
        SystemEvent(
            topic="PATH_EVENT",
            payload={"artifact": Path("runs/result.pt")},
            sender="pytest",
        )
    )

    record = json.loads(log_file.read_text(encoding="utf-8"))
    assert record["topic"] == "PATH_EVENT"
    assert record["payload"]["artifact"] == str(Path("runs/result.pt"))


def test_audit_logger_uses_unified_config_by_default(monkeypatch, tmp_path):
    db_path = tmp_path / "audit.db"

    class Config:
        def get(self, key, default=None):
            values = {
                "audit.db_path": str(db_path),
                "audit.sqlite_timeout_sec": 5.0,
                "audit.queue_get_timeout_sec": 0.01,
                "audit.batch_size": 1,
                "audit.flush_interval_sec": 0.01,
                "audit.writer_join_timeout_sec": 1.0,
            }
            return values.get(key, default)

    monkeypatch.setattr(AuditLogger, "_load_default_config", staticmethod(lambda: Config()))
    logger = AuditLogger()
    try:
        assert logger._db_path == db_path
    finally:
        logger.close()
