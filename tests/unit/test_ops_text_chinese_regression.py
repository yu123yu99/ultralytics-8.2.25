from pathlib import Path
from types import SimpleNamespace

from yolov8.utils import ops_asset, ops_feature_hub as hub, ops_inbox, ops_policy
from yolov8.utils.common.repo_hygiene import load_text_encoding_guard_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TEXT_ENCODING_GUARD = load_text_encoding_guard_config(PROJECT_ROOT / "config" / "repo_hygiene.yaml")
KNOWN_MOJIBAKE_TOKENS = tuple(_TEXT_ENCODING_GUARD.get("known_mojibake_tokens", ()))
FORBIDDEN_ENGLISH_RUNTIME_TERMS = (
    "Start",
    "Stop",
    "Browse",
    "Ready",
    "Open Folder",
    "Search log",
    "Compression Pipeline",
    "Model Export / Deployment",
    "AutoML Hyper-parameter Search",
)


def _contains_chinese(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def _assert_cn_runtime_text(text: str) -> None:
    bad_tokens = [token for token in KNOWN_MOJIBAKE_TOKENS if token in text]
    bad_terms = [term for term in FORBIDDEN_ENGLISH_RUNTIME_TERMS if term in text]

    assert text.strip()
    assert _contains_chinese(text)
    assert "???" not in text
    assert bad_tokens == []
    assert bad_terms == []


def _stub_policy_signals(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(hub, "list_ops_inbox_messages", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_remote_advice_sla_events", lambda **kwargs: [])
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="h1",
                created_at="2026-04-22 09:00:00",
                site_id="site_a",
                site_name="site_a",
                group_name="east",
                risk_level="高",
                warnings=["告警数量可能上升"],
            ),
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="h2",
                created_at="2026-04-22 09:01:00",
                site_id="site_a",
                site_name="site_a",
                group_name="east",
                risk_level="高",
                warnings=["可能出现掉线或 FPS 下降"],
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "run_field_inspection_template",
        lambda *args, **kwargs: hub.FieldInspectionTaskRecord(
            task_id="inspection_a",
            template_key="camera_enable",
            template_name="启用摄像头前检查清单",
            created_at="2026-04-22 09:02:00",
            report_path=str(tmp_path / "inspection.md"),
        ),
    )
    monkeypatch.setattr(hub, "create_alert_ticket", lambda *args, **kwargs: SimpleNamespace(ticket_id="ticket_a"))
    monkeypatch.setattr(hub, "remind_ops_inbox_messages", lambda *args, **kwargs: [])


def test_ops_policy_digest_report_stays_chinese(tmp_path, monkeypatch):
    site_root = tmp_path / "site_a"
    site_root.mkdir()
    hub.register_multi_site_project("site_a", site_root, project_root=tmp_path, site_id="site_a", group_name="east")
    _stub_policy_signals(monkeypatch, tmp_path)

    ops_policy.run_ops_policy_orchestration(project_root=tmp_path)
    report = ops_policy.generate_ops_policy_hit_digest_report(project_root=tmp_path, period_type="daily")
    markdown = Path(report.markdown_path).read_text(encoding="utf-8")

    assert "# 策略命中日报" in markdown
    assert "## 核心摘要" in markdown
    assert "## 中文建议" in markdown
    for text in [*report.summary_items, *report.suggestions, markdown]:
        _assert_cn_runtime_text(text)


def test_ops_inbox_runtime_text_stays_chinese(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="health_001",
                created_at="2026-04-22 10:00:00",
                site_id="site_a",
                site_name="site_a",
                group_name="east",
                risk_level="高",
                predicted_risk_score=82.0,
                warnings=["可能掉线"],
                suggestions=["建议提前巡检"],
                report_path=str(tmp_path / "health.md"),
            )
        ],
    )
    monkeypatch.setattr(hub, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_remote_advice_sla_events", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_multi_site_batch_tasks", lambda **kwargs: [])

    messages = ops_inbox.sync_ops_message_inbox(project_root=tmp_path)
    sample = messages[0]

    assert sample.source_type == "健康预测"
    assert "预警" in sample.title
    for text in [
        sample.source_type,
        sample.title,
        sample.summary,
        sample.status,
        sample.priority_label,
        sample.push_status,
    ]:
        _assert_cn_runtime_text(text)


def test_ops_asset_ledger_text_stays_chinese(tmp_path):
    hub.save_camera_inference_policy(
        "cam_asset",
        "camera_asset",
        model_path="yolov8/weights/best.pt",
        enabled=True,
        project_root=tmp_path,
    )

    records = ops_asset.build_ops_asset_lifecycle_snapshot(project_root=tmp_path)
    camera_record = next(item for item in records if item.asset_type == "摄像头")

    for text in [camera_record.asset_type, camera_record.status, camera_record.summary]:
        _assert_cn_runtime_text(text)
