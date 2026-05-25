import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from yolov8.utils import ops_feature_hub as hub


def test_batch_queue_phase3_priority_pause_resource_guard_and_failure_category(tmp_path, monkeypatch):
    calls = []

    def _fake_execute(task_type, **kwargs):
        calls.append(kwargs.get("source_queue_id"))
        failed = len(calls) >= 2
        item = hub.MultiSiteBatchTaskItem(
            site_id="site_a",
            site_name="一号站点",
            group_name="华东",
            project_root=str(tmp_path),
            status="失败" if failed else "已完成",
            summary="CUDA 显存不足，无法继续执行" if failed else "执行完成",
        )
        return hub.MultiSiteBatchTaskRecord(
            task_id=f"task_{len(calls)}",
            created_at="2026-04-22 09:00:00",
            task_type=task_type,
            site_group="华东",
            total_sites=1,
            success_count=0 if failed else 1,
            failed_count=1 if failed else 0,
            report_path=str(tmp_path / f"task_{len(calls)}.md"),
            finished_at="2026-04-22 09:00:01",
            items=[item],
        )

    monkeypatch.setattr(hub, "execute_multi_site_batch_task", _fake_execute)
    now = datetime.now() - timedelta(minutes=1)
    low = hub.enqueue_multi_site_batch_queue_item(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        scheduled_for=now.strftime("%Y-%m-%d %H:%M:%S"),
        source_schedule_id="manual_low",
        priority=8,
        resource_guard_enabled=True,
    )
    high = hub.enqueue_multi_site_batch_queue_item(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        scheduled_for=now.strftime("%Y-%m-%d %H:%M:%S"),
        source_schedule_id="manual_high",
        priority=1,
        concurrency_key="validate-high",
        resource_guard_enabled=True,
    )
    hub.pause_multi_site_batch_queue_item(low.queue_id, project_root=tmp_path, reason="等待窗口")

    first = hub.process_multi_site_batch_queue(
        project_root=tmp_path,
        concurrency_limit=1,
        resource_guard=lambda *_args: SimpleNamespace(allowed=True, issues=[]),
    )
    assert [item.queue_id for item in first] == [high.queue_id]
    assert first[0].status == "已完成"

    resumed = hub.resume_multi_site_batch_queue_item(low.queue_id, project_root=tmp_path)
    assert resumed.status == "排队中"
    second = hub.process_multi_site_batch_queue(
        project_root=tmp_path,
        concurrency_limit=1,
        resource_guard=lambda *_args: SimpleNamespace(allowed=True, issues=[]),
    )
    assert second[0].status == "失败"
    assert second[0].failure_category == "资源不足"
    assert second[0].failure_suggestions


def test_batch_calendar_and_health_prediction_reports(tmp_path):
    due = datetime.now() + timedelta(hours=1)
    hub.save_multi_site_batch_schedule(
        "inspection",
        project_root=tmp_path,
        site_group="华东",
        hour=due.hour,
        minute=due.minute,
        priority=2,
        resource_guard_enabled=True,
    )
    entries = hub.build_multi_site_batch_calendar(project_root=tmp_path, days=2, site_group="华东")
    assert entries
    assert entries[0].entry_type == "未来排程"
    assert entries[0].priority == 2

    snapshot_path = tmp_path / "runs" / "ops_center" / "multi_site_health_snapshots.json"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps(
            {
                "snapshots": [
                    {
                        "snapshot_id": "new",
                        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "site_id": "site_a",
                        "site_name": "一号站点",
                        "group_name": "华东",
                        "risk_score": 75,
                        "risk_level": "高",
                        "open_ticket_total": 3,
                        "alert_total": 8,
                        "latest_stability_status": "低 FPS",
                    },
                    {
                        "snapshot_id": "old",
                        "recorded_at": (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d %H:%M:%S"),
                        "site_id": "site_a",
                        "site_name": "一号站点",
                        "group_name": "华东",
                        "risk_score": 30,
                        "risk_level": "低",
                        "open_ticket_total": 0,
                        "alert_total": 1,
                        "latest_stability_status": "稳定",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    predictions = hub.generate_multi_site_health_predictions(project_root=tmp_path, site_group="华东", period_days=7)
    assert predictions[0]["risk_level"] == "高"
    assert any("告警" in item or "FPS" in item or "掉线" in item for item in predictions[0]["warnings"])
    assert Path(predictions[0]["prediction_report_path"]).is_file()


def test_topology_and_acceptance_score_reports(tmp_path, monkeypatch):
    site_root = tmp_path / "site_a"
    site_root.mkdir()
    hub.register_multi_site_project("一号站点", site_root, project_root=tmp_path, site_id="site_a", group_name="华东")
    monkeypatch.setattr(
        hub,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            hub.MultiSiteOpsSnapshot(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(site_root),
                generated_at="2026-04-22 10:00:00",
                camera_total=2,
                latest_model="weights/best.pt",
                open_ticket_total=1,
                latest_stability_status="稳定",
                risk_score=42.0,
                risk_level="中",
            )
        ],
    )
    monkeypatch.setattr(hub, "list_unified_models", lambda **kwargs: [SimpleNamespace(model_path="weights/best.pt")])
    monkeypatch.setattr(hub, "list_site_backup_records", lambda **kwargs: [SimpleNamespace(backup_dir="backup")])

    topology = hub.build_multi_site_topology_snapshot(project_root=tmp_path)
    assert topology.site_count == 1
    assert topology.camera_total == 2
    assert Path(topology.markdown_path).is_file()

    report = hub.generate_field_acceptance_score_report(project_root=tmp_path)
    assert report.score >= 75
    assert report.model_status == "通过"
    assert Path(report.markdown_path).is_file()


def test_sla_phase2_escalates_to_ticket_notification_and_duty_report(tmp_path):
    ticket = hub.create_alert_ticket(
        {"id": "sla_source", "rule_name": "远程建议", "matched_classes": "模型", "matched_count": 1},
        project_root=tmp_path,
        assignee="值班长",
    )
    advice_path = tmp_path / "runs" / "ops_center" / "remote_assistance_advice.json"
    advice_path.parent.mkdir(parents=True, exist_ok=True)
    advice_path.write_text(
        json.dumps(
            {
                "advices": [
                    {
                        "advice_id": "advice_001",
                        "imported_at": "2026-04-22 08:00:00",
                        "source_path": "remote.zip",
                        "suggestion_count": 1,
                        "report_path": "",
                        "status": "已转工单",
                        "ticket_ids": [ticket.ticket_id],
                        "suggested_assignee": "值班长",
                        "sla_hours": 1,
                        "sla_due_at": (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    messages = []
    events = hub.run_remote_advice_sla_followups(project_root=tmp_path, notification_sender=messages.append)

    assert events and events[0].event_type == "逾期升级"
    assert events[0].escalation_ticket_id
    assert events[0].notification_sent is True
    assert events[0].duty_report_path
    assert Path(events[0].duty_report_path).is_file()
