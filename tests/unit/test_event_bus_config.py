from yolov8.utils.common.event_bus import SystemEvent, _persistent_event_logger
from yolov8.apps.audit_logger import AuditLogger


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
