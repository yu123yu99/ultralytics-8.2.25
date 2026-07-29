import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.core.notification_hub import NotificationHub
from yolov8.apps.notification_delivery import (
    NotificationDeliveryPolicy,
    dispatch_notification,
    notification_delivery_status,
)
from yolov8.utils import ops_multi_site_health
from yolov8.utils import ops_release_observation
from yolov8.utils import ops_remote_assistance
from yolov8.utils.ops_feature_hub_records_runtime import (
    ModelReleaseObservationRecord,
    MultiSiteHealthPredictionFollowupRecord,
    RemoteAdviceSLAEventRecord,
)
from yolov8.utils.ops_notification_store import JsonListRecordStore
from yolov8.utils.workflow_reporter import WorkflowReporter


class _RejectingHub:
    @staticmethod
    def send(**_kwargs):
        return False


class _DelayedHub:
    def __init__(self):
        self.calls = []

    def send(self, **kwargs):
        self.calls.append(kwargs)
        return True


def _read_collection(path: Path, key: str) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))[key]


@pytest.mark.parametrize(
    ("send_function", "record"),
    [
        (
            ops_multi_site_health._send_health_prediction_followup_notification,
            MultiSiteHealthPredictionFollowupRecord(
                event_id="health_1",
                created_at="2026-07-21 10:00:00",
                site_id="site-a",
                site_name="A站",
            ),
        ),
        (
            ops_release_observation._send_release_observation_notification,
            ModelReleaseObservationRecord(
                observation_id="release_1",
                release_id="release-a",
                window_key="30m",
                window_label="30分钟",
                generated_at="2026-07-21 10:00:00",
                release_at="2026-07-21 09:30:00",
            ),
        ),
        (
            ops_remote_assistance._send_sla_followup_notification,
            RemoteAdviceSLAEventRecord(
                event_id="sla_1",
                created_at="2026-07-21 10:00:00",
                advice_id="advice-a",
                ticket_id="ticket-a",
                event_type="SLA提醒",
                status="提醒中",
            ),
        ),
    ],
)
def test_ops_notification_helpers_propagate_hub_rejection(
    monkeypatch,
    send_function,
    record,
):
    monkeypatch.setattr(NotificationHub, "instance", lambda: _RejectingHub())

    assert send_function(record) is False
    assert send_function(record, sender=lambda _message: False) is False


def test_workflow_reporter_tracks_async_delivery_completion(tmp_path):
    class _Config:
        values = {
            "workflow_reporter.output_dir": str(tmp_path / "reports"),
            "workflow_reporter.audit_log_path": str(tmp_path / "events.jsonl"),
            "workflow_reporter.filename_prefix": "Daily_Insight",
            "workflow_reporter.max_event_rows": 10,
            "workflow_reporter.notification_enabled": True,
            "workflow_reporter.notification_channels": ["wxwork"],
            "workflow_reporter.notification_force": False,
            "workflow_reporter.notification_rule_id": "workflow_daily_report",
            "workflow_reporter.delivery_state_suffix": ".delivery.json",
        }

        def get(self, key, default=None):
            return self.values.get(key, default)

    class _Hub:
        kwargs = None

        def send(self, **kwargs):
            self.kwargs = kwargs
            return True

    hub = _Hub()
    reporter = WorkflowReporter(cfg=_Config(), notification_hub=hub)
    report_path = Path(reporter.output_dir) / "report.md"
    report_path.write_text("report", encoding="utf-8")

    assert reporter._push_to_notifiers(report_path, {"day": "2026-07-21"}) is True
    submitted = reporter.get_last_delivery_state()
    assert submitted["notification_submitted"] is True
    assert submitted["notification_pending"] is True
    assert submitted["notification_sent"] is False
    assert submitted["notification_attempt_id"]
    assert callable(hub.kwargs["on_complete"])

    hub.kwargs["on_complete"]({"wxwork": False})
    completed = reporter.get_last_delivery_state()
    assert completed["notification_pending"] is False
    assert completed["notification_sent"] is False
    assert completed["notification_channel_results"] == {"wxwork": False}
    assert completed["notification_error"]
    persisted = json.loads(
        Path(str(report_path) + ".delivery.json").read_text(encoding="utf-8")
    )
    assert persisted["notification_pending"] is False
    assert persisted["notification_channel_results"] == {"wxwork": False}
    assert persisted["notification_attempt_id"] == submitted["notification_attempt_id"]


def test_multi_site_followup_persists_delayed_delivery_failure(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        ops_multi_site_health,
        "generate_multi_site_health_predictions",
        lambda **_kwargs: [
            {
                "site_id": "site-a",
                "site_name": "A站",
                "group_name": "华东",
                "predicted_risk_score": 88.0,
                "risk_level": "高",
                "warnings": ["FPS 可能下降"],
                "suggestions": ["安排预防性巡检。"],
            }
        ],
    )
    monkeypatch.setattr(
        ops_multi_site_health,
        "list_multi_site_health_prediction_followups",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        ops_multi_site_health,
        "list_multi_site_registry_sites",
        lambda **_kwargs: [],
    )
    hub = _DelayedHub()

    records = ops_multi_site_health.run_multi_site_health_prediction_followups(
        project_root=tmp_path,
        notification_hub=hub,
        create_inspection_task=False,
    )
    state_path = ops_multi_site_health._multi_site_health_prediction_followup_path(
        tmp_path
    )

    assert records[0].notification_pending is True
    assert _read_collection(state_path, "events")[0]["notification_pending"] is True
    hub.calls[0]["on_complete"]({"wxwork": False, "smtp": True})
    persisted = _read_collection(state_path, "events")[0]
    assert records[0].notification_pending is False
    assert records[0].notification_sent is False
    assert persisted["notification_channel_results"] == {
        "smtp": True,
        "wxwork": False,
    }
    assert persisted["notification_error"]
    assert persisted["notification_attempt_id"] == records[0].notification_attempt_id


def test_release_observation_persists_delayed_delivery_and_report(
    tmp_path,
    monkeypatch,
):
    released_at = datetime(2026, 7, 21, 9, 0, 0)
    release = SimpleNamespace(
        release_id="release-a",
        released_at=released_at.strftime("%Y-%m-%d %H:%M:%S"),
        model_path="weights/risky.pt",
        previous_model_path="weights/stable.pt",
    )
    samples = [
        SimpleNamespace(
            sampled_at=(released_at - timedelta(minutes=15)).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            fps=20.0,
        ),
        SimpleNamespace(
            sampled_at=(released_at + timedelta(minutes=10)).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            fps=5.0,
        ),
    ]
    monkeypatch.setattr(
        ops_release_observation,
        "list_model_release_records",
        lambda **_kwargs: [release],
    )
    monkeypatch.setattr(
        ops_release_observation,
        "list_stability_samples",
        lambda **_kwargs: samples,
    )
    monkeypatch.setattr(
        ops_release_observation,
        "list_alert_tickets",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        ops_release_observation,
        "_create_release_observation_ticket",
        lambda *_args, **_kwargs: SimpleNamespace(ticket_id="ticket-a"),
    )
    monkeypatch.setattr(
        ops_release_observation,
        "_link_release_rollback_approval",
        lambda **_kwargs: None,
    )
    hub = _DelayedHub()

    records = ops_release_observation.evaluate_model_release_observation_windows(
        project_root=tmp_path,
        release_id=release.release_id,
        now=released_at + timedelta(hours=3),
        notification_hub=hub,
    )
    risky = next(record for record in records if record.window_key == "30m")
    state_path = ops_release_observation._model_release_observation_path(tmp_path)
    pending = {
        row["observation_id"]: row
        for row in _read_collection(state_path, "observations")
    }
    callback = next(
        call["on_complete"]
        for call in hub.calls
        if call["rule_id"] == risky.observation_id
    )

    assert risky.notification_pending is True
    assert pending[risky.observation_id]["notification_pending"] is True
    assert "通知状态：发送中" in Path(risky.report_path).read_text(encoding="utf-8")
    callback({"wxwork": True})
    delivered = {
        row["observation_id"]: row
        for row in _read_collection(state_path, "observations")
    }[risky.observation_id]
    assert risky.notification_sent is True
    assert delivered["notification_sent"] is True
    assert delivered["notification_completed_at"]
    assert delivered["notification_attempt_id"] == risky.notification_attempt_id
    assert "通知状态：已送达" in Path(risky.report_path).read_text(encoding="utf-8")


def test_remote_sla_followup_persists_delayed_delivery(
    tmp_path,
    monkeypatch,
):
    now = datetime(2026, 7, 21, 10, 0, 0)
    ticket = SimpleNamespace(
        ticket_id="ticket-a",
        status="待处理",
        assignee="值班长",
        reminder_count=0,
        escalation_level=0,
        note="",
    )
    advice_path = ops_remote_assistance._remote_assistance_path(tmp_path)
    advice_path.parent.mkdir(parents=True, exist_ok=True)
    advice_path.write_text(
        json.dumps(
            {
                "advices": [
                    {
                        "advice_id": "advice-a",
                        "imported_at": "2026-07-21 08:00:00",
                        "source_path": "remote.zip",
                        "ticket_ids": [ticket.ticket_id],
                        "suggested_assignee": "值班长",
                        "sla_due_at": (now + timedelta(minutes=30)).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ops_remote_assistance,
        "list_alert_tickets",
        lambda **_kwargs: [ticket],
    )
    monkeypatch.setattr(
        ops_remote_assistance,
        "update_alert_ticket",
        lambda *_args, **_kwargs: None,
    )
    hub = _DelayedHub()

    records = ops_remote_assistance.run_remote_advice_sla_followups(
        project_root=tmp_path,
        now=now,
        notification_hub=hub,
        create_escalation_ticket=False,
        write_duty_report=False,
    )
    state_path = ops_remote_assistance._remote_assistance_sla_path(tmp_path)

    assert records[0].notification_pending is True
    assert _read_collection(state_path, "events")[0]["notification_pending"] is True
    hub.calls[0]["on_complete"]({"smtp": True})
    persisted = _read_collection(state_path, "events")[0]
    assert records[0].notification_sent is True
    assert persisted["notification_sent"] is True
    assert persisted["notification_channel_results"] == {"smtp": True}


def test_dispatch_ignores_rejected_and_duplicate_completion_callbacks():
    states = []

    class _SynchronousRejectingHub:
        @staticmethod
        def send(**kwargs):
            kwargs["on_complete"]({"wxwork": True})
            return False

    rejected = dispatch_notification(
        message="test",
        send_kwargs={"rule_id": "reject"},
        notification_hub=_SynchronousRejectingHub(),
        on_state_change=states.append,
    )
    assert rejected.dispatch_accepted is False
    assert rejected.sent is False
    assert len(states) == 1

    hub = _DelayedHub()
    states.clear()
    pending = dispatch_notification(
        message="test",
        send_kwargs={"rule_id": "duplicate"},
        notification_hub=hub,
        on_state_change=states.append,
    )
    assert pending.pending is True
    callback = hub.calls[0]["on_complete"]
    callback({"wxwork": True})
    callback({"wxwork": False})
    assert len(states) == 2
    assert states[-1].sent is True


def test_notification_store_rejects_older_attempt_overwrite(tmp_path):
    path = tmp_path / "observations.json"
    store = JsonListRecordStore(
        path=path,
        collection="observations",
        id_field="observation_id",
        limit=10,
    )
    delivered = ModelReleaseObservationRecord(
        observation_id="observe-a",
        release_id="release-a",
        window_key="30m",
        window_label="30分钟",
        generated_at="2026-07-21 10:00:00",
        release_at="2026-07-21 09:00:00",
        notification_dispatch_accepted=True,
        notification_sent=True,
        notification_completed_at="2026-07-21 10:00:01",
        notification_attempt_id="new",
        notification_attempt_started_at="2026-07-21 10:00:00.200000000",
    )
    stale_pending = ModelReleaseObservationRecord(
        observation_id="observe-a",
        release_id="release-a",
        window_key="30m",
        window_label="30分钟",
        generated_at="2026-07-21 10:00:00",
        release_at="2026-07-21 09:00:00",
        notification_dispatch_accepted=True,
        notification_pending=True,
        notification_attempt_id="old",
        notification_attempt_started_at="2026-07-21 10:00:00.100000000",
    )

    store.upsert(delivered)
    store.upsert(stale_pending)
    persisted = _read_collection(path, "observations")[0]
    assert persisted["notification_attempt_id"] == "new"
    assert persisted["notification_sent"] is True
    assert notification_delivery_status(persisted) == "已送达"


@pytest.mark.parametrize("value", [0, -1, True, "invalid", float("nan")])
def test_notification_delivery_policy_rejects_invalid_timeout(value):
    with pytest.raises(ValueError, match="pending_timeout_sec"):
        NotificationDeliveryPolicy.from_config(
            {"notification.pending_timeout_sec": value}
        )


def test_multi_site_followup_retries_stale_pending_after_restart(
    tmp_path,
    monkeypatch,
):
    now = datetime.now()
    stale = MultiSiteHealthPredictionFollowupRecord(
        event_id="health-stale",
        created_at=(now - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
        site_id="site-a",
        site_name="A站",
        notification_dispatch_accepted=True,
        notification_pending=True,
        notification_attempt_id="interrupted",
        notification_attempt_started_at=(now - timedelta(minutes=5)).isoformat(),
    )
    path = ops_multi_site_health._multi_site_health_prediction_followup_path(
        tmp_path
    )
    JsonListRecordStore(path, "events", "event_id", 500).upsert(stale)
    monkeypatch.setattr(
        ops_multi_site_health,
        "generate_multi_site_health_predictions",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        ops_multi_site_health,
        "list_multi_site_registry_sites",
        lambda **_kwargs: [],
    )
    hub = _DelayedHub()

    created = ops_multi_site_health.run_multi_site_health_prediction_followups(
        project_root=tmp_path,
        notification_hub=hub,
        config={"notification.pending_timeout_sec": 30.0},
        create_inspection_task=False,
    )
    pending = _read_collection(path, "events")[0]
    assert created == []
    assert hub.calls[0]["force"] is True
    assert pending["notification_pending"] is True
    assert pending["notification_attempt_id"] != "interrupted"
    hub.calls[0]["on_complete"]({"wxwork": True})
    assert _read_collection(path, "events")[0]["notification_sent"] is True


def test_release_observation_retries_stale_pending_after_restart(
    tmp_path,
    monkeypatch,
):
    released_at = datetime(2026, 7, 21, 9, 0, 0)
    now = released_at + timedelta(hours=3)
    release = SimpleNamespace(
        release_id="release-restart",
        released_at=released_at.strftime("%Y-%m-%d %H:%M:%S"),
        model_path="weights/risky.pt",
        previous_model_path="weights/stable.pt",
    )
    stale = ModelReleaseObservationRecord(
        observation_id="observe_release-restart_30m",
        release_id=release.release_id,
        window_key="30m",
        window_label="30分钟",
        generated_at=(now - timedelta(minutes=5)).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        release_at=release.released_at,
        ticket_id="ticket-a",
        notification_dispatch_accepted=True,
        notification_pending=True,
        notification_attempt_id="interrupted",
        notification_attempt_started_at=(now - timedelta(minutes=5)).isoformat(),
    )
    path = ops_release_observation._model_release_observation_path(tmp_path)
    JsonListRecordStore(path, "observations", "observation_id", 500).upsert(
        stale
    )
    monkeypatch.setattr(
        ops_release_observation,
        "list_model_release_records",
        lambda **_kwargs: [release],
    )
    monkeypatch.setattr(
        ops_release_observation,
        "list_stability_samples",
        lambda **_kwargs: [
            SimpleNamespace(
                sampled_at=(released_at - timedelta(minutes=15)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                fps=20.0,
            ),
            SimpleNamespace(
                sampled_at=(released_at + timedelta(minutes=10)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                fps=5.0,
            ),
        ],
    )
    monkeypatch.setattr(
        ops_release_observation,
        "list_alert_tickets",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        ops_release_observation,
        "_link_release_rollback_approval",
        lambda **_kwargs: None,
    )
    hub = _DelayedHub()

    records = ops_release_observation.evaluate_model_release_observation_windows(
        project_root=tmp_path,
        release_id=release.release_id,
        now=now,
        notification_hub=hub,
        config={"notification.pending_timeout_sec": 30.0},
    )
    recovered = next(
        record for record in records if record.observation_id == stale.observation_id
    )
    call = next(
        item for item in hub.calls if item["rule_id"] == stale.observation_id
    )
    assert call["force"] is True
    assert recovered.notification_pending is True
    assert recovered.notification_attempt_id != "interrupted"
    call["on_complete"]({"smtp": True})
    persisted = {
        row["observation_id"]: row
        for row in _read_collection(path, "observations")
    }[stale.observation_id]
    assert persisted["notification_sent"] is True


def test_remote_sla_retries_stale_pending_after_restart(tmp_path):
    now = datetime(2026, 7, 21, 10, 0, 0)
    stale = RemoteAdviceSLAEventRecord(
        event_id="sla-stale",
        created_at=(now - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
        advice_id="advice-a",
        ticket_id="ticket-a",
        event_type="SLA提醒",
        status="提醒中",
        notification_dispatch_accepted=True,
        notification_pending=True,
        notification_attempt_id="interrupted",
        notification_attempt_started_at=(now - timedelta(minutes=5)).isoformat(),
    )
    path = ops_remote_assistance._remote_assistance_sla_path(tmp_path)
    JsonListRecordStore(path, "events", "event_id", 500).upsert(stale)
    hub = _DelayedHub()

    created = ops_remote_assistance.run_remote_advice_sla_followups(
        project_root=tmp_path,
        now=now,
        notification_hub=hub,
        config={"notification.pending_timeout_sec": 30.0},
        create_escalation_ticket=False,
        write_duty_report=False,
    )
    pending = _read_collection(path, "events")[0]
    assert created == []
    assert hub.calls[0]["force"] is True
    assert pending["notification_pending"] is True
    assert pending["notification_attempt_id"] != "interrupted"
    hub.calls[0]["on_complete"]({"smtp": True})
    assert _read_collection(path, "events")[0]["notification_sent"] is True
