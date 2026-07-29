import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from yolov8.utils import ops_feature_hub as hub


def test_run_ops_center_storage_tiering_creates_archive_bundle(tmp_path):
    ops_root = tmp_path / "runs" / "ops_center"
    ops_root.mkdir(parents=True)
    active_index = ops_root / "multi_site_batch_tasks.json"
    active_index.write_text('{"tasks": []}', encoding="utf-8")
    old_report = ops_root / "reports" / "old_report.md"
    old_report.parent.mkdir(parents=True, exist_ok=True)
    old_report.write_text("# old\n", encoding="utf-8")
    old_json = ops_root / "reports" / "old_report.json"
    old_json.write_text("{}", encoding="utf-8")

    old_ts = 946684800  # 2000-01-01
    os.utime(old_report, (old_ts, old_ts))
    os.utime(old_json, (old_ts, old_ts))

    policy = hub.set_ops_center_storage_policy(
        project_root=tmp_path,
        retention_days=7,
        archive_retention_days=30,
        hot_index_limit=1,
        cleanup_enabled=True,
        compress=True,
        note="测试冷热分层策略",
    )
    record = hub.run_ops_center_storage_tiering(project_root=tmp_path)
    restored = hub.restore_ops_center_archive_bundle(record.tiering_id, project_root=tmp_path)
    cleanup = hub.run_ops_center_history_cleanup(project_root=tmp_path, keep_latest=5)

    assert policy.hot_index_limit == 20
    assert record.hot_file_total >= 1
    assert record.cold_file_total >= 2
    assert Path(record.archive_dir).is_dir()
    assert Path(record.markdown_path).is_file()
    assert Path(record.json_path).is_file()
    assert Path(record.archive_zip_path).is_file()
    assert (ops_root / "ops_center_storage_active_manifest.json").is_file()
    assert restored.restored_file_total >= 2
    assert Path(restored.manifest_path).is_file()
    assert hub.list_ops_center_storage_restore_records(project_root=tmp_path)[0].restore_id == restored.restore_id
    assert Path(str(cleanup["markdown_path"])).is_file()
    assert "兼容归档" in Path(record.markdown_path).read_text(encoding="utf-8")


def test_ops_inbox_sync_update_and_convert_ticket(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="health_001",
                created_at="2026-04-22 10:00:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_level="高",
                predicted_risk_score=82.0,
                warnings=["可能掉线"],
                suggestions=["建议提前巡检。"],
                report_path=str(tmp_path / "health.md"),
                notification_dispatch_accepted=True,
                notification_pending=True,
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_runtime_guard_alert_events",
        lambda **kwargs: [
            hub.RuntimeGuardAlertEvent(
                event_id="guard_001",
                created_at="2026-04-22 10:05:00",
                category="FPS",
                severity="高",
                summary="FPS 持续偏低",
                details="低于 5 FPS",
                ticket_id="ticket_guard",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_model_release_observations",
        lambda **kwargs: [
            hub.ModelReleaseObservationRecord(
                observation_id="obs_001",
                release_id="release_001",
                window_key="30m",
                window_label="上线后 30 分钟",
                generated_at="2026-04-22 10:10:00",
                release_at="2026-04-22 10:00:00",
                status="建议回滚",
                verdict="告警上升，建议回滚",
                ticket_id="ticket_obs",
                report_path=str(tmp_path / "obs.md"),
                notification_dispatch_accepted=True,
                notification_error="smtp 发送失败",
                notification_completed_at="2026-04-22 10:11:00",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_remote_advice_sla_events",
        lambda **kwargs: [
            hub.RemoteAdviceSLAEventRecord(
                event_id="sla_001",
                created_at="2026-04-22 10:20:00",
                advice_id="advice_001",
                ticket_id="ticket_sla",
                event_type="逾期升级",
                status="已升级",
                assignee="值班工程师",
                summary="已超过 SLA 时限",
                report_path=str(tmp_path / "sla.md"),
                notification_dispatch_accepted=True,
                notification_sent=True,
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_batch_tasks",
        lambda **kwargs: [
            hub.MultiSiteBatchTaskRecord(
                task_id="batch_001",
                created_at="2026-04-22 10:30:00",
                task_type="validate",
                site_group="华东",
                total_sites=2,
                success_count=1,
                failed_count=1,
                report_path=str(tmp_path / "batch.md"),
                items=[hub.MultiSiteBatchTaskItem(site_id="site_a", site_name="一号站点")],
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "create_alert_ticket",
        lambda *args, **kwargs: SimpleNamespace(ticket_id="ticket_generated_001"),
    )

    messages = hub.sync_ops_message_inbox(project_root=tmp_path)
    assert len(messages) == 5
    assert messages[0].status == "待办"
    assert messages[0].priority_label in {"紧急", "高", "普通", "低"}
    assert messages[0].push_status in {
        "已送达",
        "发送中",
        "发送失败",
        "待发送",
        "待推送",
    }
    push_statuses = {
        item.source_type: item.push_status
        for item in messages
    }
    assert push_statuses["健康预测"] == "发送中"
    assert push_statuses["上线观察"] == "发送失败"
    assert push_statuses["远程建议"] == "已送达"

    updated = hub.update_ops_inbox_message(messages[0].message_id, project_root=tmp_path, status="已读")
    assert updated.status == "已读"
    bulk = hub.bulk_update_ops_inbox_messages([item.message_id for item in messages[:2]], project_root=tmp_path, status="已读")
    assert len(bulk) == 2
    reminded = hub.remind_ops_inbox_messages([messages[1].message_id], project_root=tmp_path, note="请今日处理")
    assert reminded and reminded[0].reminder_count >= 1
    merged = hub.merge_duplicate_ops_inbox_messages(project_root=tmp_path)
    assert merged

    converted = hub.convert_ops_inbox_message_to_ticket(messages[0].message_id, project_root=tmp_path)
    assert converted.status == "已转工单"
    assert converted.converted_ticket_id == "ticket_generated_001"


def test_generate_ops_periodic_digest_report_writes_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "list_runtime_guard_alert_events",
        lambda **kwargs: [hub.RuntimeGuardAlertEvent(event_id="guard_001", created_at="2026-04-22 10:00:00", category="资源", severity="高", summary="内存增长")],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="health_001",
                created_at="2026-04-22 10:01:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_level="高",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_model_release_observations",
        lambda **kwargs: [
            hub.ModelReleaseObservationRecord(
                observation_id="obs_001",
                release_id="release_001",
                window_key="2h",
                window_label="上线后 2 小时",
                generated_at="2026-04-22 10:02:00",
                release_at="2026-04-22 08:00:00",
                verdict="基本稳定",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_batch_tasks",
        lambda **kwargs: [
            hub.MultiSiteBatchTaskRecord(
                task_id="batch_001",
                created_at="2026-04-22 10:03:00",
                task_type="backup",
                total_sites=2,
                success_count=1,
                failed_count=1,
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_validation_report_records",
        lambda **kwargs: [
            hub.ValidationReportRecord(
                generated_at="2026-04-22 10:04:00",
                model_path="weights/best.pt",
                dataset_path="data.yaml",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_field_acceptance_score_reports",
        lambda **kwargs: [
            hub.FieldAcceptanceScoreReport(
                report_id="accept_001",
                generated_at="2026-04-22 10:05:00",
                score=92.0,
                grade="优秀",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_production_duty_daily_reports",
        lambda **kwargs: [
            hub.ProductionDutyDailyReport(
                report_id="duty_001",
                report_date="2026-04-22",
                generated_at="2026-04-22 10:06:00",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            hub.MultiSiteOpsSnapshot(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(tmp_path),
                generated_at="2026-04-22 10:07:00",
                risk_score=82.0,
                risk_level="高",
            )
        ],
    )

    report = hub.generate_ops_periodic_digest_report(period_type="weekly", project_root=tmp_path, site_filter="site:site_a")
    schedule = hub.save_ops_periodic_digest_schedule(
        project_root=tmp_path,
        period_type="weekly",
        site_filter="site:site_a",
        hour=9,
        minute=0,
        distribution_targets=["现场团队"],
    )
    due_reports = hub.run_due_ops_periodic_digest_schedules(project_root=tmp_path, now=datetime(2099, 1, 1, 10, 0, 0))
    signed = hub.update_ops_periodic_digest_report(report.report_id, project_root=tmp_path, signoff_status="已签收", signed_by="负责人")
    distributed = hub.record_ops_periodic_digest_distribution(report.report_id, project_root=tmp_path, channel="测试", recipient="现场团队")
    archived = hub.archive_ops_periodic_digest_report(report.report_id, project_root=tmp_path)
    bundle = hub.export_ops_periodic_digest_bundle([report.report_id], project_root=tmp_path, site_filter="site:site_a")

    assert report.period_type == "weekly"
    assert report.site_scope_label == "站点 site_a"
    assert schedule.schedule_id
    assert due_reports
    assert signed.signoff_status == "已签收"
    assert distributed.distribution_records
    assert archived.archived is True
    assert Path(str(bundle["zip_path"])).is_file()
    assert Path(report.markdown_path).is_file()
    assert Path(report.html_path).is_file()
    assert Path(report.pdf_path).is_file()
    assert "当前最高风险站点" in Path(report.markdown_path).read_text(encoding="utf-8")


def test_build_multi_site_effect_comparison_report_writes_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "build_model_data_runtime_correlation_report",
        lambda **kwargs: hub.OpsCorrelationReport(
            report_id="corr_001",
            generated_at="2026-04-22 10:00:00",
            release_id="release_001",
            model_path="weights/release.pt",
            dataset_snapshot_id="snapshot_001",
            dataset_name="施工数据集",
            before_fps=18.0,
            after_fps=22.0,
            before_alerts=6,
            after_alerts=3,
            verdict="上线后整体变好。",
            suggestions=["建议继续观察。"],
        ),
    )
    monkeypatch.setattr(
        hub,
        "list_model_release_records",
        lambda **kwargs: [
            hub.ModelReleaseRecord(
                release_id="release_001",
                released_at="2026-04-22 09:00:00",
                model_path="weights/release.pt",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_snapshots",
        lambda **kwargs: [
            hub.MultiSiteHealthSnapshotRecord(
                snapshot_id="before_001",
                recorded_at="2026-04-22 08:30:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_score=68.0,
                alert_total=5,
            ),
            hub.MultiSiteHealthSnapshotRecord(
                snapshot_id="after_001",
                recorded_at="2026-04-22 10:30:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_score=42.0,
                alert_total=2,
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            hub.MultiSiteOpsSnapshot(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(tmp_path),
                generated_at="2026-04-22 10:40:00",
                risk_score=42.0,
                risk_level="低",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_alert_tickets",
        lambda **kwargs: [
            hub.AlertTicketRecord(
                ticket_id="ticket_before",
                alert_id="alert_before",
                created_at="2026-04-22 08:45:00",
                updated_at="2026-04-22 08:45:00",
                rule_name="未戴安全帽",
                camera_id="cam_a",
                category="安全帽",
            ),
            hub.AlertTicketRecord(
                ticket_id="ticket_after",
                alert_id="alert_after",
                created_at="2026-04-22 10:45:00",
                updated_at="2026-04-22 10:45:00",
                rule_name="未戴安全帽",
                camera_id="cam_a",
                category="安全帽",
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_camera_inference_policies",
        lambda **kwargs: [
            hub.CameraInferencePolicy(
                camera_id="cam_a",
                camera_label="A门",
                model_path="weights/release.pt",
                confidence=0.45,
                roi="0,0,100,100",
                alert_rule="未戴安全帽",
                enabled=True,
            )
        ],
    )

    report = hub.build_multi_site_effect_comparison_report(project_root=tmp_path)
    listed = hub.list_multi_site_effect_comparison_reports(project_root=tmp_path)

    assert report.improved_sites == 1
    assert report.regressed_sites == 0
    assert Path(report.markdown_path).is_file()
    assert Path(report.html_path).is_file()
    assert Path(report.pdf_path).is_file()
    assert report.camera_rows and report.camera_rows[0]["camera_id"] == "cam_a"
    assert report.class_deltas and report.class_deltas[0]["category"] == "安全帽"
    assert report.model_diffs
    assert report.roi_rule_rows and "未戴安全帽" in report.roi_rule_rows[0]["alert_rule"]
    markdown_text = Path(report.markdown_path).read_text(encoding="utf-8")
    assert "摄像头级变化" in markdown_text
    assert "ROI/规则复盘" in markdown_text
    assert "??" not in markdown_text
    assert listed and listed[0].report_id == report.report_id
