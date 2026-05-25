import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from yolov8.utils.ops_feature_hub import (
    build_multi_site_batch_report_summary,
    create_alert_ticket,
    create_tickets_from_remote_advice,
    generate_multi_site_health_trend_report,
    import_remote_assistance_advice,
    list_alert_tickets,
    list_multi_site_batch_queue_items,
    list_multi_site_batch_schedules,
    list_multi_site_batch_tasks,
    list_remote_advice_sla_events,
    map_remote_advice_to_ticket_template,
    record_multi_site_health_snapshot,
    register_multi_site_project,
    run_multi_site_batch_scheduler_cycle,
    run_remote_advice_sla_followups,
    save_multi_site_batch_schedule,
)


def _prepare_model(root: Path, name: str = "site_best.pt") -> Path:
    model_path = root / "yolov8" / "weights" / name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"fake model")
    return model_path


def _write_site_config(
    root: Path,
    infer_model: str,
    train_model: str,
    dataset_path: str = "datasets/mock.yaml",
) -> None:
    if dataset_path:
        dataset_file = root / dataset_path
        dataset_file.parent.mkdir(parents=True, exist_ok=True)
        dataset_file.write_text("path: mock\ntrain: images\nval: images\nnames:\n  0: target\n", encoding="utf-8")
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "prediction": {"model_path": infer_model},
                "training": {"model_path": train_model},
                "data": {"dataset_path": dataset_path},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_multi_site_batch_scheduler_cycle_processes_due_schedule(tmp_path):
    site_a = tmp_path / "site_a"
    site_a.mkdir()
    _prepare_model(site_a)
    _write_site_config(site_a, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt")
    register_multi_site_project("一号站点", site_a, project_root=tmp_path, group_name="华东")

    schedule = save_multi_site_batch_schedule(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        hour=0,
        minute=0,
        retry_limit=1,
        note="夜间批量验证",
    )
    now = datetime.now() + timedelta(days=1, hours=1)
    result = run_multi_site_batch_scheduler_cycle(
        project_root=tmp_path,
        now=now,
        validate_runner=lambda model, dataset, imgsz: {"mAP50": 0.86, "Recall": 0.82, "Precision": 0.91},
    )

    assert len(result["queued"]) == 1
    assert len(result["processed"]) == 1
    assert result["processed"][0].status == "已完成"
    assert Path(result["processed"][0].report_path).is_file()

    tasks = list_multi_site_batch_tasks(project_root=tmp_path)
    assert tasks[0].source_schedule_id == schedule.schedule_id
    assert tasks[0].attempt_index == 1
    assert tasks[0].duration_seconds >= 0

    queue_items = list_multi_site_batch_queue_items(project_root=tmp_path)
    assert queue_items[0].status == "已完成"
    assert queue_items[0].last_task_id == tasks[0].task_id

    schedules = list_multi_site_batch_schedules(project_root=tmp_path)
    assert schedules[0].last_status == "已完成"
    assert schedules[0].total_runs >= 1


def test_multi_site_batch_scheduler_retries_failed_sites_and_builds_summary(tmp_path):
    site_a = tmp_path / "site_a"
    site_b = tmp_path / "site_b"
    site_a.mkdir()
    site_b.mkdir()
    _prepare_model(site_a)
    _prepare_model(site_b)
    _write_site_config(site_a, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt", "datasets/site_a.yaml")
    _write_site_config(site_b, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt", "")
    register_multi_site_project("一号站点", site_a, project_root=tmp_path, site_id="site_a", group_name="华东")
    register_multi_site_project("二号站点", site_b, project_root=tmp_path, site_id="site_b", group_name="华东")

    save_multi_site_batch_schedule(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        hour=0,
        minute=0,
        retry_limit=1,
        retry_interval_minutes=5,
        note="失败自动重试验证",
    )
    now = datetime.now() + timedelta(days=1, hours=1)
    first = run_multi_site_batch_scheduler_cycle(
        project_root=tmp_path,
        now=now,
        validate_runner=lambda model, dataset, imgsz: {"mAP50": 0.81, "Recall": 0.78, "Precision": 0.88},
    )

    assert first["processed"][0].status == "待重试"
    queue_items = list_multi_site_batch_queue_items(project_root=tmp_path)
    assert queue_items[0].target_site_ids == ["site_b"]

    _write_site_config(site_b, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt", "datasets/site_b.yaml")
    second = run_multi_site_batch_scheduler_cycle(
        project_root=tmp_path,
        now=now + timedelta(minutes=6),
        validate_runner=lambda model, dataset, imgsz: {"mAP50": 0.83, "Recall": 0.80, "Precision": 0.89},
    )

    assert second["processed"][0].status == "已完成"
    tasks = list_multi_site_batch_tasks(project_root=tmp_path)
    assert tasks[0].total_sites == 1
    assert tasks[1].total_sites == 2

    summary = build_multi_site_batch_report_summary(project_root=tmp_path, task_type="validate", site_group="华东", days=30)
    assert summary.task_count == 2
    assert summary.total_sites == 3
    assert summary.total_failures == 1
    assert summary.failure_reasons
    assert Path(summary.markdown_path).is_file()
    assert Path(summary.json_path).is_file()


def test_multi_site_batch_scheduler_allows_custom_validate_runner_without_default_resource_guard(tmp_path):
    site_a = tmp_path / "site_a"
    site_a.mkdir()
    _prepare_model(site_a)
    _write_site_config(site_a, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt")
    register_multi_site_project("一号站点", site_a, project_root=tmp_path, group_name="华东")

    save_multi_site_batch_schedule(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        hour=0,
        minute=0,
        retry_limit=0,
        note="自定义验证执行器资源放行",
    )
    now = datetime.now() + timedelta(days=1, hours=1)
    result = run_multi_site_batch_scheduler_cycle(
        project_root=tmp_path,
        now=now,
        validate_runner=lambda model, dataset, imgsz: {"mAP50": 0.88, "Recall": 0.84, "Precision": 0.92},
    )

    assert result["processed"][0].status == "已完成"
    assert result["processed"][0].resource_guard_status == "已通过"


def test_remote_advice_sla_followups_create_reminders_and_escalations(tmp_path):
    advice_zip = tmp_path / "remote_advice.zip"
    with zipfile.ZipFile(advice_zip, "w") as zf:
        zf.writestr(
            "fix_suggestions.json",
            json.dumps({"suggestions": ["立即检查模型发布状态", "清理异常日志并回传报告"]}, ensure_ascii=False),
        )

    record = import_remote_assistance_advice(advice_zip, project_root=tmp_path)
    mapped = map_remote_advice_to_ticket_template(
        project_root=tmp_path,
        advice_id=record.advice_id,
        assignee="值班长",
        sla_hours=1,
    )
    tickets = create_tickets_from_remote_advice(project_root=tmp_path, advice_id=record.advice_id)
    due_dt = datetime.strptime(mapped.sla_due_at, "%Y-%m-%d %H:%M:%S")

    reminder_events = run_remote_advice_sla_followups(
        project_root=tmp_path,
        now=due_dt - timedelta(minutes=30),
        reminder_hours=2,
    )
    escalation_events = run_remote_advice_sla_followups(
        project_root=tmp_path,
        now=due_dt + timedelta(minutes=5),
        reminder_hours=2,
    )

    assert tickets
    assert any(item.event_type == "SLA提醒" for item in reminder_events)
    assert any(item.event_type == "逾期升级" for item in escalation_events)

    ticket = next(item for item in list_alert_tickets(project_root=tmp_path) if item.ticket_id == tickets[0].ticket_id)
    advice_events = list_remote_advice_sla_events(project_root=tmp_path)
    assert ticket.sla_status == "已逾期升级"
    assert ticket.reminder_count >= 1
    assert ticket.escalation_level >= 1
    assert "逾期升级" in ticket.note
    assert len(advice_events) >= 2


def test_multi_site_health_trend_report_exposes_chart_fields(tmp_path):
    site_a = tmp_path / "site_a"
    site_a.mkdir()
    register_multi_site_project("一号站点", site_a, project_root=tmp_path, group_name="华东")

    create_alert_ticket({"id": "alert_a", "rule_name": "高风险告警", "matched_classes": "helmet", "matched_count": 2}, project_root=site_a)
    record_multi_site_health_snapshot(project_root=tmp_path, recorded_at=datetime.now() - timedelta(days=1))
    create_alert_ticket({"id": "alert_b", "rule_name": "高风险告警", "matched_classes": "helmet", "matched_count": 3}, project_root=site_a)
    record_multi_site_health_snapshot(project_root=tmp_path, recorded_at=datetime.now())

    bundle = generate_multi_site_health_trend_report(project_root=tmp_path, site_group="华东", period_days=7)

    assert bundle.point_count >= 2
    assert bundle.risk_trend
    assert bundle.alert_trend
    assert bundle.top_risk_sites
    assert bundle.alert_peak_days
    assert bundle.alert_calendar
    assert Path(bundle.markdown_path).is_file()
