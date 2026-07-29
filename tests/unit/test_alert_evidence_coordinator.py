from types import SimpleNamespace

from yolov8.core.alert_evidence import AlertEvidenceCoordinator
from yolov8.apps.alert_rule_engine import AlertRuleEngine


class FakeAuditLogger:
    def __init__(self):
        self.records = []
        self.callbacks = []
        self.failure_callbacks = []
        self.ready = []
        self.failed = []
        self.patch_path_result = True

    def log_alert(self, record, on_persisted=None, on_failed=None):
        self.records.append(record)
        self.callbacks.append(on_persisted)
        self.failure_callbacks.append(on_failed)
        return True

    def persist(self, index, alert_id):
        self.callbacks[index](alert_id, self.records[index])

    def fail(self, index, error):
        self.failure_callbacks[index](self.records[index], error)

    def patch_clip_path(self, alert_id, path):
        self.ready.append((alert_id, path))
        return self.patch_path_result

    def patch_clip_error(self, alert_id, error):
        self.failed.append((alert_id, error))
        return True


class FakeClipper:
    def __init__(self):
        self.tasks = []

    def trigger_clip(self, **kwargs):
        self.tasks.append(kwargs)


class FakeNotificationHub:
    def __init__(self):
        self.messages = []

    def send(self, **kwargs):
        self.messages.append(kwargs)


def _event(camera_id, rule_id="rule"):
    return SimpleNamespace(
        rule_id=rule_id,
        rule_name=f"Rule {camera_id}",
        triggered_at=1000.0 + camera_id,
        matched_count=1,
        matched_classes=["person"],
        actions_executed=["log"],
        cam_id=camera_id,
    )


def test_coordinator_routes_exact_committed_ids_to_camera_clippers() -> None:
    audit = FakeAuditLogger()
    hub = FakeNotificationHub()
    clippers = {0: FakeClipper(), 1: FakeClipper()}
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        clipper_resolver=clippers.get,
        notification_hub=hub,
        nvr_enabled=True,
    )

    assert coordinator.submit(_event(0, "shared-rule"))
    assert coordinator.submit(_event(1, "shared-rule"))
    assert [record.camera_id for record in audit.records] == [0, 1]
    assert [record.clip_status for record in audit.records] == ["pending", "pending"]

    audit.persist(1, 202)
    audit.persist(0, 101)

    assert clippers[0].tasks[0]["alert_db_id"] == 101
    assert clippers[1].tasks[0]["alert_db_id"] == 202
    clippers[0].tasks[0]["on_done"](101, "camera_0/101.mp4")
    clippers[1].tasks[0]["on_done"](202, "camera_1/202.mp4")

    assert audit.ready == [
        (101, "camera_0/101.mp4"),
        (202, "camera_1/202.mp4"),
    ]
    assert [message["clip_path"] for message in hub.messages] == [
        "camera_0/101.mp4",
        "camera_1/202.mp4",
    ]
    assert [message["throttle_key"] for message in hub.messages] == [
        "shared-rule:camera:0",
        "shared-rule:camera:1",
    ]


def test_coordinator_freezes_evidence_intent_until_commit_and_records_failure() -> None:
    audit = FakeAuditLogger()
    hub = FakeNotificationHub()
    clipper = FakeClipper()
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        clipper_resolver=lambda _camera_id: clipper,
        notification_hub=hub,
        nvr_enabled=True,
    )

    assert coordinator.submit(_event(3))
    coordinator.configure(nvr_enabled=False)
    audit.persist(0, 303)

    assert clipper.tasks[0]["alert_db_id"] == 303
    clipper.tasks[0]["on_error"](303, "disk full")
    assert audit.failed == [(303, "disk full")]
    assert "disk full" in hub.messages[0]["clip_path"]


def test_coordinator_marks_non_nvr_alert_disabled_and_notifies_after_commit() -> None:
    audit = FakeAuditLogger()
    hub = FakeNotificationHub()
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        notification_hub=hub,
        nvr_enabled=False,
    )

    assert coordinator.submit(_event(2))
    assert audit.records[0].clip_status == "disabled"
    audit.persist(0, 22)

    assert audit.ready == []
    assert audit.failed == []
    assert hub.messages[0]["clip_path"] == "No evidence clip"


def test_alert_rule_engine_submits_to_coordinator_without_guessing_last_row() -> None:
    class CoordinatorProbe:
        def __init__(self):
            self.configurations = []
            self.events = []

        def configure(self, **kwargs):
            self.configurations.append(kwargs)

        def submit(self, event):
            self.events.append(event)
            return True

    coordinator = CoordinatorProbe()
    engine = AlertRuleEngine(evidence_coordinator=coordinator)
    event = _event(7, "durable-rule")

    engine.enable_nvr(True)
    engine._audit_log_with_nvr(event)

    assert coordinator.events == [event]
    assert coordinator.configurations[0]["nvr_enabled"] is True


def test_coordinator_reports_audit_persistence_failure() -> None:
    audit = FakeAuditLogger()
    hub = FakeNotificationHub()
    clipper = FakeClipper()
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        clipper_resolver=lambda _camera_id: clipper,
        notification_hub=hub,
        nvr_enabled=True,
    )

    assert coordinator.submit(_event(4))
    audit.fail(0, "database is read-only")

    assert clipper.tasks == []
    assert "Audit persistence failed" in hub.messages[0]["clip_path"]
    assert "read-only" in hub.messages[0]["clip_path"]


def test_coordinator_does_not_report_ready_when_path_patch_fails() -> None:
    audit = FakeAuditLogger()
    audit.patch_path_result = False
    hub = FakeNotificationHub()
    clipper = FakeClipper()
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        clipper_resolver=lambda _camera_id: clipper,
        notification_hub=hub,
        nvr_enabled=True,
    )

    assert coordinator.submit(_event(5))
    audit.persist(0, 505)
    clipper.tasks[0]["on_done"](505, "camera_5/505.mp4")

    assert audit.ready == [(505, "camera_5/505.mp4")]
    assert audit.failed and audit.failed[0][0] == 505
    assert "path persistence failed" in hub.messages[0]["clip_path"]
