import json
import time

from yolov8.apps.audit_logger import AuditLogger
from yolov8.gui.core import model_switch_audit


class _Config:
    def __init__(self, values=None):
        self._values = dict(values or {})

    def get(self, key, default=None):
        return self._values.get(key, default)


class _FakeAuditLogger:
    def __init__(self):
        self.events = []

    def log_ops_event(self, event_type, payload):
        self.events.append((event_type, payload))


def test_record_model_switch_audit_builds_correlated_payload(monkeypatch):
    target = _FakeAuditLogger()
    monkeypatch.setattr(
        model_switch_audit,
        "resolve_ops_operator",
        lambda operator=None: operator or "值班员",
    )

    written = model_switch_audit.record_model_switch_audit(
        operation_id="switch-001",
        status=model_switch_audit.MODEL_SWITCH_STATUS_FAILED,
        requested_model="weights/new.pt",
        previous_model="weights/old.pt",
        restored_model="weights/old.pt",
        error="load failed",
        runtime_active=True,
        audit_logger=target,
    )

    assert written is True
    assert target.events == [
        (
            model_switch_audit.MODEL_SWITCH_EVENT_TYPE,
            {
                "operation_id": "switch-001",
                "status": "failed",
                "requested_model": "weights/new.pt",
                "previous_model": "weights/old.pt",
                "restored_model": "weights/old.pt",
                "error": "load failed",
                "runtime_active": True,
                "operator": "值班员",
                "source": "gui",
            },
        )
    ]


def test_record_model_switch_audit_failure_does_not_escape(monkeypatch):
    class _BrokenAuditLogger:
        def log_ops_event(self, event_type, payload):
            raise OSError("disk unavailable")

    monkeypatch.setattr(model_switch_audit, "resolve_ops_operator", lambda operator=None: "")

    assert model_switch_audit.record_model_switch_audit(
        operation_id="switch-002",
        status=model_switch_audit.MODEL_SWITCH_STATUS_REQUESTED,
        requested_model="weights/new.pt",
        audit_logger=_BrokenAuditLogger(),
    ) is False


def test_record_model_switch_audit_reports_queue_rejection():
    class _RejectingAuditLogger:
        def log_ops_event(self, event_type, payload):
            return False

    assert model_switch_audit.record_model_switch_audit(
        operation_id="switch-rejected",
        status=model_switch_audit.MODEL_SWITCH_STATUS_REQUESTED,
        requested_model="weights/new.pt",
        audit_logger=_RejectingAuditLogger(),
    ) is False


def test_record_model_switch_audit_operator_resolution_failure_does_not_escape(monkeypatch):
    monkeypatch.setattr(
        model_switch_audit,
        "resolve_ops_operator",
        lambda operator=None: (_ for _ in ()).throw(RuntimeError("config unavailable")),
    )

    assert model_switch_audit.record_model_switch_audit(
        operation_id="switch-operator-error",
        status=model_switch_audit.MODEL_SWITCH_STATUS_REQUESTED,
        requested_model="weights/new.pt",
        audit_logger=_FakeAuditLogger(),
    ) is False


def test_audit_logger_persists_and_filters_model_switch_events(tmp_path):
    db_path = tmp_path / "audit.db"
    audit = AuditLogger(
        db_path=str(db_path),
        cfg=_Config(
            {
                "audit.queue_get_timeout_sec": 0.01,
                "audit.batch_size": 1,
                "audit.flush_interval_sec": 0.01,
                "audit.writer_join_timeout_sec": 2.0,
            }
        ),
    )
    audit.log_ops_event(
        model_switch_audit.MODEL_SWITCH_EVENT_TYPE,
        {
            "operation_id": "switch-003",
            "status": "succeeded",
            "requested_model": "weights/best.pt",
        },
    )
    audit.log_ops_event("cluster_change", {"status": "completed"})
    audit.close()

    rows = audit.query_ops_events(
        0,
        time.time() + 1,
        event_type=model_switch_audit.MODEL_SWITCH_EVENT_TYPE,
    )

    assert len(rows) == 1
    assert rows[0]["event_type"] == model_switch_audit.MODEL_SWITCH_EVENT_TYPE
    assert json.loads(rows[0]["payload"])["operation_id"] == "switch-003"
    assert audit.verify_ledger_integrity() is True
