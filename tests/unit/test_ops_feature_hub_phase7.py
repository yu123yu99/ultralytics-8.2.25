from pathlib import Path
from types import SimpleNamespace

from yolov8.utils import ops_feature_hub as hub


def test_health_prediction_followups_create_notification_and_inspection(tmp_path, monkeypatch):
    site_root = tmp_path / "site_a"
    site_root.mkdir()
    hub.register_multi_site_project("一号站点", site_root, project_root=tmp_path, site_id="site_a", group_name="华东")

    prediction_report = tmp_path / "prediction.md"
    prediction_report.write_text("# 预测\n", encoding="utf-8")

    monkeypatch.setattr(
        hub,
        "generate_multi_site_health_predictions",
        lambda **kwargs: [
            {
                "site_id": "site_a",
                "site_name": "一号站点",
                "group_name": "华东",
                "predicted_risk_score": 82.0,
                "risk_level": "高",
                "risk_delta": 18.0,
                "alert_delta": 5,
                "warnings": ["可能出现掉线或 FPS 下降", "告警数量可能上升"],
                "suggestions": ["建议提前安排巡检。"],
                "prediction_report_path": str(prediction_report),
            }
        ],
    )

    def _inspection(template_key, **kwargs):
        report_path = tmp_path / "inspection.md"
        report_path.write_text("# 巡检\n", encoding="utf-8")
        return hub.FieldInspectionTaskRecord(
            task_id="inspect_001",
            template_key=template_key,
            template_name="摄像头启用前巡检",
            created_at="2026-04-22 10:00:00",
            status="需处理",
            report_path=str(report_path),
        )

    monkeypatch.setattr(hub, "run_field_inspection_template", _inspection)

    messages = []
    events = hub.run_multi_site_health_prediction_followups(project_root=tmp_path, notification_sender=messages.append)

    assert events and events[0].notification_sent is True
    assert events[0].inspection_task_id == "inspect_001"
    assert Path(events[0].report_path).is_file()
    assert messages

    again = hub.run_multi_site_health_prediction_followups(project_root=tmp_path, notification_sender=messages.append)
    assert again == []


def test_field_acceptance_score_archive_and_export_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            hub.MultiSiteOpsSnapshot(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(tmp_path),
                generated_at="2026-04-22 10:00:00",
                camera_total=2,
                latest_model="weights/best.pt",
                open_ticket_total=0,
                latest_stability_status="稳定",
                latest_backup_dir="backup",
                risk_score=22.0,
                risk_level="低",
            )
        ],
    )
    monkeypatch.setattr(hub, "list_unified_models", lambda **kwargs: [SimpleNamespace(model_path="weights/best.pt")])
    monkeypatch.setattr(hub, "list_site_backup_records", lambda **kwargs: [SimpleNamespace(backup_dir="backup")])
    monkeypatch.setattr(hub, "list_multi_site_batch_schedules", lambda **kwargs: [SimpleNamespace(schedule_id="schedule_001")])
    monkeypatch.setattr(hub, "list_multi_site_batch_queue_items", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_remote_advice_sla_events", lambda **kwargs: [])

    report_a = hub.generate_field_acceptance_score_report(project_root=tmp_path)
    report_b = hub.generate_field_acceptance_score_report(project_root=tmp_path)

    archived = hub.archive_field_acceptance_score_report(report_a.report_id, project_root=tmp_path)
    assert archived.archived is True
    assert Path(archived.archive_dir).is_dir()

    bundle = hub.export_field_acceptance_score_bundle([report_a.report_id, report_b.report_id], project_root=tmp_path)
    assert Path(bundle.manifest_path).is_file()
    assert Path(bundle.html_path).is_file()
    assert Path(bundle.pdf_path).is_file()
    assert Path(bundle.zip_path).is_file()
    assert "趋势对比" in Path(bundle.manifest_path).read_text(encoding="utf-8")


def test_export_multi_site_batch_report_bundle(tmp_path, monkeypatch):
    summary_md = tmp_path / "summary.md"
    summary_json = tmp_path / "summary.json"
    summary_md.write_text("# 汇总\n", encoding="utf-8")
    summary_json.write_text("{}", encoding="utf-8")
    summary = hub.MultiSiteBatchReportSummary(
        report_id="summary_001",
        generated_at="2026-04-22 10:00:00",
        task_count=3,
        total_sites=6,
        success_rate=83.33,
        total_failures=1,
        avg_duration_seconds=12.4,
        latest_task_id="task_003",
        markdown_path=str(summary_md),
        json_path=str(summary_json),
        failure_reasons=[{"reason": "缺少数据集路径", "count": 1}],
        group_distribution={"华东": 4, "华南": 2},
        task_type_distribution={"validate": 3},
        rows=[
            hub.MultiSiteBatchReportRow(
                task_id="task_003",
                created_at="2026-04-22 09:00:00",
                task_type="validate",
                site_group="华东",
                total_sites=3,
                success_rate=66.67,
                failed_count=1,
                duration_seconds=15.0,
                top_failure_reason="缺少数据集路径",
                report_path=str(tmp_path / "task_003.md"),
            )
        ],
    )
    calendar_entries = [
        hub.MultiSiteBatchCalendarEntry(
            entry_id="schedule_001",
            date_label="2026-04-23",
            time_label="02:00",
            entry_type="未来排程",
            title="validate / 华东",
            status="启用",
            site_group="华东",
            task_type="validate",
            priority=2,
        ),
        hub.MultiSiteBatchCalendarEntry(
            entry_id="queue_001",
            date_label="2026-04-23",
            time_label="03:00",
            entry_type="队列/重试",
            title="validate / 待重试",
            status="待重试",
            site_group="华东",
            task_type="validate",
            priority=1,
        ),
    ]
    monkeypatch.setattr(hub, "build_multi_site_batch_report_summary", lambda **kwargs: summary)
    monkeypatch.setattr(hub, "build_multi_site_batch_calendar", lambda **kwargs: calendar_entries)

    bundle = hub.export_multi_site_batch_report_bundle(project_root=tmp_path, task_type="validate", site_group="华东", days=30)
    manifest_text = Path(bundle.manifest_path).read_text(encoding="utf-8")

    assert Path(bundle.html_path).is_file()
    assert Path(bundle.pdf_path).is_file()
    assert Path(bundle.zip_path).is_file()
    assert "月视图摘要" in manifest_text
    assert "Top 失败根因" in manifest_text
    assert "站点分布" in manifest_text
