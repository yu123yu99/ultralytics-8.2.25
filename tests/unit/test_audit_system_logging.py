import builtins
import types

from yolov8.core.security import audit_engine, audit_ledger
from yolov8.utils.common.event_bus import SystemEvent
from yolov8.utils.system import audit_trail, system_health


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))


def test_audit_ledger_logs_corrupt_last_hash(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(audit_ledger, "logger", fake_logger)
    ledger_path = tmp_path / "audit_ledger.jsonl"
    ledger_path.write_text("{not-json", encoding="utf-8")

    ledger = audit_ledger.AuditLedger(ledger_path=str(ledger_path))

    assert ledger.previous_hash == "0" * 64
    assert any("failed to load last hash" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_audit_engine_logs_history_load_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(audit_engine, "logger", fake_logger)
    engine = audit_engine.AuditEngine(log_dir=str(tmp_path), audit_file="audit.jsonl")
    engine.audit_path.write_text("{not-json", encoding="utf-8")

    assert engine.get_history() == []
    assert any("history load failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_audit_engine_logs_persistent_write_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(audit_engine, "logger", fake_logger)
    engine = audit_engine.AuditEngine(log_dir=str(tmp_path), audit_file="audit.jsonl")

    def _broken_open(*_args, **_kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(builtins, "open", _broken_open)
    event = SystemEvent(topic="SYSTEM_OP", payload={"action": "train", "params": {}, "result": "ok"})

    engine._on_audit_event(event)

    assert any("persistent write failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_system_audit_trail_logs_flush_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(audit_trail, "logger", fake_logger)
    audit_trail.SystemAuditTrail._instance = None
    tracker = audit_trail.SystemAuditTrail(capacity=2, log_dir=str(tmp_path))
    tracker.trail.append({"component": "ui", "action": "click"})

    def _broken_open(*_args, **_kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(builtins, "open", _broken_open)

    tracker.flush_to_disk()

    assert any("flush failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True
    audit_trail.SystemAuditTrail._instance = None


def test_system_health_logs_nvml_failures(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(system_health, "logger", fake_logger)
    monkeypatch.setattr(system_health, "HAS_NVML", True)
    monkeypatch.setattr(
        system_health,
        "pynvml",
        types.SimpleNamespace(
            nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("init failed")),
            nvmlShutdown=lambda: (_ for _ in ()).throw(RuntimeError("shutdown failed")),
        ),
        raising=False,
    )
    service = object.__new__(system_health.SystemHealthService)
    service.nvml_active = False

    service._init_nvml()
    service.nvml_active = True
    service.shutdown()

    messages = [call[0] for call in fake_logger.debug_calls]
    assert any("NVML initialization failed" in message for message in messages)
    assert any("NVML shutdown failed" in message for message in messages)
    assert all(call[2].get("exc_info") is True for call in fake_logger.debug_calls)
