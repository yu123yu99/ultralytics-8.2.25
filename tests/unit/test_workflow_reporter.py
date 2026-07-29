from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest
import yaml

from yolov8.utils.workflow_reporter import WorkflowReporter
from yolov8.utils.workflow_reporter_config import (
    WorkflowReporterSettings,
    load_workflow_reporter_settings,
)


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class FlatConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class KeywordConfig(FlatConfig):
    def get(self, key: str, *, default=None):
        return self.values.get(key, default)


class FakeHub:
    def __init__(self, result: bool = True, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict] = []

    def send(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


DAY = datetime.date(2026, 7, 17)


def config_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "workflow_reporter.output_dir": "runs/reports/workflow",
        "workflow_reporter.audit_log_path": "logs/events.jsonl",
        "workflow_reporter.filename_prefix": "Daily_Insight",
        "workflow_reporter.max_event_rows": 2,
        "workflow_reporter.notification_enabled": False,
        "workflow_reporter.notification_channels": ["wxwork", "smtp"],
        "workflow_reporter.notification_force": False,
        "workflow_reporter.notification_rule_id": "workflow_daily_report",
        "workflow_reporter.delivery_state_suffix": ".delivery.json",
    }
    values.update(overrides)
    return values


def write_events(path: Path, events: list[object]) -> None:
    path.write_text(
        "\n".join(json.dumps(event, ensure_ascii=False) for event in events),
        encoding="utf-8",
    )


def test_canonical_configs_share_workflow_reporter_contract() -> None:
    sections = []
    for path in CANONICAL_CONFIGS:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        sections.append(data["workflow_reporter"])
    assert all(section == sections[0] for section in sections[1:])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("workflow_reporter.output_dir", ""),
        ("workflow_reporter.audit_log_path", None),
        ("workflow_reporter.filename_prefix", " "),
        ("workflow_reporter.max_event_rows", 0),
        ("workflow_reporter.notification_enabled", "yes"),
        ("workflow_reporter.notification_channels", "smtp"),
        ("workflow_reporter.notification_channels", ["smtp", "smtp"]),
        ("workflow_reporter.notification_channels", ["unknown"]),
        ("workflow_reporter.notification_channels", [""]),
        ("workflow_reporter.notification_force", 1),
        ("workflow_reporter.notification_rule_id", ""),
        ("workflow_reporter.delivery_state_suffix", ""),
        ("workflow_reporter.delivery_state_suffix", "../delivery.json"),
    ],
)
def test_settings_reject_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        WorkflowReporterSettings.from_config(
            FlatConfig(config_values(**{key: value}))
        )


def test_settings_require_all_values_and_support_default_loader(monkeypatch) -> None:
    values = config_values()
    assert WorkflowReporterSettings.from_config(KeywordConfig(values)).max_event_rows == 2
    del values["workflow_reporter.max_event_rows"]
    with pytest.raises(KeyError, match="max_event_rows"):
        WorkflowReporterSettings.from_config(FlatConfig(values))

    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: FlatConfig(config_values()),
    )
    assert load_workflow_reporter_settings().filename_prefix == "Daily_Insight"


def test_report_uses_actual_events_escapes_cells_limits_rows_and_is_atomic(tmp_path: Path) -> None:
    audit_log = tmp_path / "events.jsonl"
    write_events(
        audit_log,
        [
            {
                "timestamp": "2026-07-17T08:00:00",
                "topic": "VLM_ANALYSIS",
                "payload": {"message": "checked|frame", "status": "ok"},
            },
            {
                "timestamp": "2026-07-17T09:00:00",
                "topic": "SECURITY_ALERT",
                "payload": {"message": "door\nopen", "severity": "CRITICAL"},
            },
            {
                "timestamp": "2026-07-17T10:00:00",
                "topic": "OTHER",
                "payload": {"message": "third"},
            },
            {
                "timestamp": "2026-07-16T10:00:00",
                "topic": "OLD",
                "payload": {"message": "ignored"},
            },
        ],
    )
    audit_log.write_text("\n" + audit_log.read_text(encoding="utf-8"), encoding="utf-8")
    reporter = WorkflowReporter(
        output_dir=str(tmp_path / "reports"),
        cfg=FlatConfig(config_values()),
        today_provider=lambda: DAY,
    )
    report_path = Path(reporter.generate_daily_report(str(audit_log)))
    text = report_path.read_text(encoding="utf-8")

    assert report_path.name == "Daily_Insight_2026-07-17.md"
    assert "审计事件总数: 3" in text
    assert "VLM 分析触发: 1" in text
    assert "严重告警: 1" in text
    assert "checked/frame" in text
    assert "door open" in text
    assert "third" not in text
    assert "优先复核 1 条严重告警" in text
    assert "80%" not in text
    assert not list(report_path.parent.glob("*.tmp"))
    state = reporter.get_last_delivery_state()
    assert state["summary"]["topic_counts"] == {
        "OTHER": 1,
        "SECURITY_ALERT": 1,
        "VLM_ANALYSIS": 1,
    }
    assert state["notification_submitted"] is False
    state["summary"].clear()
    assert reporter.get_last_delivery_state()["summary"]["total_events"] == 3


def test_report_submits_notification_hub_with_configured_contract(tmp_path: Path) -> None:
    audit_log = tmp_path / "events.jsonl"
    write_events(
        audit_log,
        [{"timestamp": "2026-07-17T08:00:00", "topic": "NORMAL", "payload": {}}],
    )
    hub = FakeHub()
    values = config_values(
        **{
            "workflow_reporter.notification_enabled": True,
            "workflow_reporter.notification_force": True,
        }
    )
    reporter = WorkflowReporter(
        output_dir=str(tmp_path / "reports"),
        cfg=FlatConfig(values),
        notification_hub=hub,
        today_provider=lambda: DAY,
    )
    path = reporter.generate_daily_report(str(audit_log))
    assert path is not None
    state = reporter.get_last_delivery_state()
    assert state["notification_submitted"] is True
    assert state["notification_pending"] is True
    assert len(hub.calls) == 1
    call = dict(hub.calls[0])
    assert callable(call.pop("on_complete"))
    assert call == {
        "rule_id": "workflow_daily_report",
        "force": True,
        "channels": ("wxwork", "smtp"),
        "rule_name": "每日运营洞察报告",
        "triggered_at": "2026-07-17",
        "matched_classes": "事件 1 / 严重告警 0",
        "clip_path": str(Path(path).resolve()),
    }
    sidecar = Path(str(path) + ".delivery.json")
    assert json.loads(sidecar.read_text(encoding="utf-8"))["notification_pending"] is True
    text = Path(path).read_text(encoding="utf-8")
    assert "当日未记录严重告警" in text
    assert "当日未触发 VLM 分析" in text


def test_report_handles_missing_empty_read_and_write_failures(tmp_path: Path, monkeypatch) -> None:
    reporter = WorkflowReporter(
        output_dir=str(tmp_path / "reports"),
        cfg=FlatConfig(config_values()),
        today_provider=lambda: DAY,
    )
    assert reporter.generate_daily_report(str(tmp_path / "missing.jsonl")) is None

    empty = tmp_path / "empty.jsonl"
    write_events(empty, [{"timestamp": "2026-07-16T00:00:00"}])
    assert reporter.generate_daily_report(str(empty)) is None

    monkeypatch.setattr(
        reporter,
        "_load_events_for_day",
        lambda *_args: (_ for _ in ()).throw(OSError("read denied")),
    )
    assert reporter.generate_daily_report(str(empty)) is None

    monkeypatch.setattr(
        reporter,
        "_load_events_for_day",
        lambda *_args: [{"timestamp": "2026-07-17T00:00:00", "topic": "TEST"}],
    )
    monkeypatch.setattr(
        reporter,
        "_write_report",
        lambda *_args: (_ for _ in ()).throw(OSError("write denied")),
    )
    assert reporter.generate_daily_report(str(empty)) is None


def test_notification_disabled_false_rejected_and_exception_paths(tmp_path: Path, monkeypatch) -> None:
    report = tmp_path / "report.md"
    report.write_text("report", encoding="utf-8")
    disabled = WorkflowReporter(
        output_dir=str(tmp_path / "disabled"),
        cfg=FlatConfig(config_values()),
    )
    assert disabled._push_to_notifiers(report) is False

    values = config_values(**{"workflow_reporter.notification_enabled": True})
    rejected = WorkflowReporter(
        output_dir=str(tmp_path / "rejected"),
        cfg=FlatConfig(values),
        notification_hub=FakeHub(result=False),
    )
    assert rejected._push_to_notifiers(report, {"day": "2026-07-17"}) is False

    failing = WorkflowReporter(
        output_dir=str(tmp_path / "failing"),
        cfg=FlatConfig(values),
        notification_hub=FakeHub(error=RuntimeError("offline")),
    )
    assert failing._push_to_notifiers(report) is False
    with pytest.raises(FileNotFoundError):
        failing._push_to_notifiers(tmp_path / "missing.md")

    default_hub = FakeHub()
    monkeypatch.setattr(
        "yolov8.apps.notification_hub.NotificationHub.instance",
        lambda _cfg=None: default_hub,
    )
    resolved = WorkflowReporter(
        output_dir=str(tmp_path / "resolved"),
        cfg=FlatConfig(values),
    )
    assert resolved._push_to_notifiers(report) is True
    assert resolved._resolve_notification_hub() is default_hub


def test_reporter_rejects_invalid_explicit_output_directory() -> None:
    with pytest.raises(ValueError, match="output_dir"):
        WorkflowReporter(output_dir="", cfg=FlatConfig(config_values()))


def test_reporter_isolates_late_callbacks_by_report_and_attempt(tmp_path: Path) -> None:
    hub = FakeHub()
    reporter = WorkflowReporter(
        output_dir=str(tmp_path),
        cfg=FlatConfig(
            config_values(
                **{"workflow_reporter.notification_enabled": True}
            )
        ),
        notification_hub=hub,
    )
    report_a = tmp_path / "a.md"
    report_b = tmp_path / "b.md"
    report_a.write_text("a", encoding="utf-8")
    report_b.write_text("b", encoding="utf-8")

    reporter._push_to_notifiers(report_a, {"day": "2026-07-20"})
    reporter._push_to_notifiers(report_b, {"day": "2026-07-21"})
    report_b_attempt = reporter.get_last_delivery_state()[
        "notification_attempt_id"
    ]
    hub.calls[0]["on_complete"]({"wxwork": False})

    latest = reporter.get_last_delivery_state()
    sidecar_a = json.loads(
        Path(str(report_a) + ".delivery.json").read_text(encoding="utf-8")
    )
    assert latest["summary"] == {"day": "2026-07-21"}
    assert latest["notification_pending"] is True
    assert latest["notification_attempt_id"] == report_b_attempt
    assert sidecar_a["summary"] == {"day": "2026-07-20"}
    assert sidecar_a["notification_error"]

    reporter._push_to_notifiers(report_b, {"day": "2026-07-21"})
    hub.calls[2]["on_complete"]({"wxwork": True})
    hub.calls[1]["on_complete"]({"wxwork": False})
    sidecar_b = json.loads(
        Path(str(report_b) + ".delivery.json").read_text(encoding="utf-8")
    )
    assert sidecar_b["notification_sent"] is True
    assert reporter.get_last_delivery_state()["notification_sent"] is True
