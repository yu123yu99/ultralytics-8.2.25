from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

from yolov8.utils import ops_feature_hub as hub


def test_ops_policy_orchestration_combines_signals_and_writes_weekly_note(tmp_path, monkeypatch):
    site_root = tmp_path / "site_a"
    site_root.mkdir()
    hub.register_multi_site_project(
        "一号站点",
        site_root,
        project_root=tmp_path,
        site_id="site_a",
        group_name="华东",
    )

    monkeypatch.setattr(
        hub,
        "list_ops_inbox_messages",
        lambda **kwargs: [
            hub.OpsInboxMessage(
                message_id="msg_001",
                created_at="2026-04-22 10:00:00",
                updated_at="2026-04-22 10:00:00",
                source_type="健康预测",
                source_id="health_001",
                title="一号站点高风险",
                summary="告警上升且 FPS 下降",
                severity="高",
                site_id="site_a",
                site_name="一号站点",
                priority=1,
                priority_label="紧急",
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="health_a",
                created_at="2026-04-22 10:01:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_level="高",
                predicted_risk_score=88.0,
                warnings=["告警数量可能上升"],
            ),
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="health_b",
                created_at="2026-04-22 10:02:00",
                site_id="site_a",
                site_name="一号站点",
                group_name="华东",
                risk_level="高",
                predicted_risk_score=90.0,
                warnings=["可能出现掉线或 FPS 下降"],
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "list_multi_site_batch_tasks",
        lambda **kwargs: [
            hub.MultiSiteBatchTaskRecord(
                task_id="batch_001",
                created_at="2026-04-22 10:03:00",
                task_type="sync",
                site_group="华东",
                total_sites=1,
                failed_count=1,
                items=[hub.MultiSiteBatchTaskItem(site_id="site_a", site_name="一号站点", group_name="华东", status="失败")],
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
                generated_at="2026-04-22 10:04:00",
                release_at="2026-04-22 09:30:00",
                verdict="告警上升，建议回滚",
                suggestions=["建议暂停扩大同步。"],
            )
        ],
    )
    monkeypatch.setattr(
        hub,
        "run_field_inspection_template",
        lambda *args, **kwargs: hub.FieldInspectionTaskRecord(
            task_id="inspection_001",
            template_key="camera_enable",
            template_name="启用摄像头前检查清单",
            created_at="2026-04-22 10:05:00",
            report_path=str(tmp_path / "inspection.md"),
        ),
    )
    monkeypatch.setattr(hub, "create_alert_ticket", lambda *args, **kwargs: SimpleNamespace(ticket_id="ticket_001"))
    monkeypatch.setattr(hub, "remind_ops_inbox_messages", lambda message_ids, **kwargs: [SimpleNamespace(message_id=item) for item in message_ids])

    records = hub.run_ops_policy_orchestration(project_root=tmp_path)

    assert records
    record = records[0]
    assert record.site_id == "site_a"
    assert record.severity == "高"
    assert {"生成巡检任务", "暂停站点同步", "生成处置工单", "记录周报备注"}.issubset(
        {item["name"] for item in record.actions}
    )
    assert Path(record.markdown_path).is_file()
    assert hub.list_ops_policy_orchestration_runs(project_root=tmp_path)[0].execution_id == record.execution_id
    assert "策略编排暂停同步" in hub.list_multi_site_registry_sites(project_root=tmp_path, enabled_only=False)[0].note
    assert hub.sync_multi_site_configuration(project_root=tmp_path, target_site_ids=["site_a"]) == []

    monkeypatch.setattr(hub, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_validation_report_records", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_field_acceptance_score_reports", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_production_duty_daily_reports", lambda **kwargs: [])
    monkeypatch.setattr(
        hub,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            hub.MultiSiteOpsSnapshot(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(site_root),
                generated_at="2026-04-22 10:06:00",
                risk_score=88.0,
                risk_level="高",
            )
        ],
    )
    digest = hub.generate_ops_periodic_digest_report(project_root=tmp_path, site_filter="site:site_a")
    assert "策略编排执行 1 次" in Path(digest.markdown_path).read_text(encoding="utf-8")


def test_ops_policy_orchestration_dry_run_does_not_pause_site(tmp_path, monkeypatch):
    site_root = tmp_path / "site_b"
    site_root.mkdir()
    hub.register_multi_site_project("二号站点", site_root, project_root=tmp_path, site_id="site_b")
    monkeypatch.setattr(hub, "list_ops_inbox_messages", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="h1",
                created_at="2026-04-22 10:00:00",
                site_id="site_b",
                site_name="二号站点",
                risk_level="高",
                warnings=["告警数量可能上升"],
            ),
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="h2",
                created_at="2026-04-22 10:01:00",
                site_id="site_b",
                site_name="二号站点",
                risk_level="高",
                warnings=["可能出现掉线或 FPS 下降"],
            ),
        ],
    )

    records = hub.run_ops_policy_orchestration(project_root=tmp_path, dry_run=True)

    assert records and records[0].status == "预演"
    assert "策略编排暂停同步" not in hub.list_multi_site_registry_sites(project_root=tmp_path, enabled_only=False)[0].note


def test_ops_policy_schedule_simulation_restore_rollback_and_trend(tmp_path, monkeypatch):
    site_root = tmp_path / "site_c"
    site_root.mkdir()
    hub.register_multi_site_project("三号站点", site_root, project_root=tmp_path, site_id="site_c")
    monkeypatch.setattr(hub, "list_ops_inbox_messages", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="hc1",
                created_at="2026-04-22 09:00:00",
                site_id="site_c",
                site_name="三号站点",
                risk_level="高",
                warnings=["告警数量可能上升"],
            ),
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="hc2",
                created_at="2026-04-22 09:01:00",
                site_id="site_c",
                site_name="三号站点",
                risk_level="高",
                warnings=["可能出现掉线或 FPS 下降"],
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "run_field_inspection_template",
        lambda *args, **kwargs: hub.FieldInspectionTaskRecord(
            task_id="inspection_c",
            template_key="camera_enable",
            template_name="启用摄像头前检查清单",
            created_at="2026-04-22 09:02:00",
            report_path=str(tmp_path / "inspection_c.md"),
        ),
    )
    monkeypatch.setattr(hub, "create_alert_ticket", lambda *args, **kwargs: SimpleNamespace(ticket_id="ticket_c"))
    monkeypatch.setattr(hub, "remind_ops_inbox_messages", lambda *args, **kwargs: [])

    simulations = hub.simulate_ops_policy_orchestration(project_root=tmp_path)
    assert simulations and simulations[0].matched_signal_count == 2
    assert hub.list_ops_policy_simulations(project_root=tmp_path)[0].simulation_id == simulations[0].simulation_id

    previews = hub.preview_ops_policy_actions_for_approval(project_root=tmp_path)
    assert previews and previews[0].approval_required is True
    assert Path(previews[0].markdown_path).is_file()
    assert hub.list_ops_policy_approval_previews(project_root=tmp_path)[0].preview_id == previews[0].preview_id

    schedule = hub.save_ops_policy_schedule(
        project_root=tmp_path,
        interval_minutes=15,
        max_retries=2,
        backoff_minutes=5,
        now=datetime(2026, 4, 22, 9, 0, 0),
    )
    assert schedule.next_run_at == "2026-04-22 09:15:00"
    due = hub.run_due_ops_policy_schedules(project_root=tmp_path, now=datetime(2026, 4, 22, 9, 16, 0))
    assert due and due[0].produced_count == 1
    execution = hub.list_ops_policy_orchestration_runs(project_root=tmp_path)[0]
    assert execution.site_id == "site_c"
    assert "策略编排暂停同步" in hub.list_multi_site_registry_sites(project_root=tmp_path, enabled_only=False)[0].note

    trend = hub.build_ops_policy_trend_snapshot(project_root=tmp_path, days=7)
    assert trend.total_runs >= 1
    assert trend.active_paused_site_count == 1
    assert trend.schedule_count == 1

    digest = hub.generate_ops_policy_hit_digest_report(
        project_root=tmp_path,
        period_type="daily",
    )
    assert digest.total_runs >= 1
    assert digest.estimated_manual_minutes_saved > 0
    assert Path(digest.markdown_path).is_file()
    assert hub.list_ops_policy_digest_reports(project_root=tmp_path)[0].report_id == digest.report_id

    impact = hub.build_ops_policy_impact_analysis(
        project_root=tmp_path,
        days=7,
    )
    assert impact.high_risk_handled >= 1
    assert impact.estimated_risk_reduction > 0
    assert Path(impact.markdown_path).is_file()
    assert hub.list_ops_policy_impact_analyses(project_root=tmp_path)[0].analysis_id == impact.analysis_id

    rollback = hub.rollback_ops_policy_execution(execution.execution_id, project_root=tmp_path, note="测试回滚")
    assert rollback.affected_site_ids == ["site_c"]
    assert "策略编排暂停同步" not in hub.list_multi_site_registry_sites(project_root=tmp_path, enabled_only=False)[0].note
    assert hub.list_ops_policy_rollbacks(project_root=tmp_path)[0].rollback_id == rollback.rollback_id

    skipped = hub.release_ops_policy_sync_pause(project_root=tmp_path, site_id="site_c")
    assert skipped.status == "跳过"


def test_ops_policy_schedule_failure_retry_and_backoff(tmp_path, monkeypatch):
    schedule = hub.save_ops_policy_schedule(
        project_root=tmp_path,
        interval_minutes=30,
        max_retries=2,
        backoff_minutes=5,
        now=datetime(2026, 4, 22, 9, 0, 0),
    )
    assert schedule.max_retries == 2
    assert schedule.backoff_minutes == 5

    def _raise_once(**kwargs):
        raise RuntimeError("模拟策略数据源不可用")

    monkeypatch.setattr(hub, "run_ops_policy_orchestration", _raise_once)
    failed = hub.run_due_ops_policy_schedules(project_root=tmp_path, now=datetime(2026, 4, 22, 9, 31, 0))
    assert failed and failed[0].retry_count == 1
    assert failed[0].next_retry_at == "2026-04-22 09:36:00"
    assert "模拟策略数据源不可用" in failed[0].last_error
    assert "失败" in failed[0].last_status

    monkeypatch.setattr(hub, "run_ops_policy_orchestration", lambda **kwargs: [SimpleNamespace(execution_id="exec_retry_ok")])
    recovered = hub.run_due_ops_policy_schedules(project_root=tmp_path, now=datetime(2026, 4, 22, 9, 36, 0))
    assert recovered and recovered[0].retry_count == 0
    assert recovered[0].last_error == ""
    assert recovered[0].last_status == "命中 1 条"


def test_ops_policy_digest_schedule_leaderboard_and_approval_closed_loop(tmp_path, monkeypatch):
    site_root = tmp_path / "site_d"
    site_root.mkdir()
    hub.register_multi_site_project("四号站点", site_root, project_root=tmp_path, site_id="site_d", group_name="华东")
    monkeypatch.setattr(hub, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(hub, "list_remote_advice_sla_events", lambda **kwargs: [])
    monkeypatch.setattr(
        hub,
        "list_multi_site_health_prediction_followups",
        lambda **kwargs: [
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="hd1",
                created_at="2026-04-22 09:00:00",
                site_id="site_d",
                site_name="四号站点",
                risk_level="高",
                warnings=["告警数量可能上升"],
            ),
            hub.MultiSiteHealthPredictionFollowupRecord(
                event_id="hd2",
                created_at="2026-04-22 09:01:00",
                site_id="site_d",
                site_name="四号站点",
                risk_level="高",
                warnings=["可能出现掉线或 FPS 下降"],
            ),
        ],
    )
    monkeypatch.setattr(
        hub,
        "run_field_inspection_template",
        lambda *args, **kwargs: hub.FieldInspectionTaskRecord(
            task_id="inspection_d",
            template_key="camera_enable",
            template_name="启用摄像头前检查清单",
            created_at="2026-04-22 09:02:00",
            report_path=str(tmp_path / "inspection_d.md"),
        ),
    )
    monkeypatch.setattr(hub, "create_alert_ticket", lambda *args, **kwargs: SimpleNamespace(ticket_id="ticket_d"))
    monkeypatch.setattr(hub, "remind_ops_inbox_messages", lambda *args, **kwargs: [])

    previews = hub.preview_ops_policy_actions_for_approval(project_root=tmp_path)
    assert previews and previews[0].approval_required is True

    approval = hub.create_ops_policy_approval_from_preview(
        previews[0].preview_id,
        project_root=tmp_path,
        operator="测试员",
        note="先巡检再自动处置",
        conclusion="同意执行",
    )
    assert approval.status == "待审批"
    assert Path(approval.report_path).is_file()

    approved = hub.approve_ops_policy_approval(
        approval.approval_id,
        project_root=tmp_path,
        operator="测试员",
        note="确认执行",
        conclusion="执行闭环",
    )
    assert approved.status == "已执行"
    assert approved.execution_id
    assert "审批通过" in "".join(approved.decision_log)

    builtin_templates = hub.list_ops_policy_digest_delivery_templates(project_root=tmp_path)
    assert any(item.name == "华东高风险摘要" and item.delivery_message_types == ["high_risk"] for item in builtin_templates)
    assert any(item.name == "华东收益变化" and item.delivery_message_types == ["benefit"] for item in builtin_templates)
    digest_template = hub.save_ops_policy_digest_delivery_template(
        project_root=tmp_path,
        name="华东仅高风险投递",
        delivery_scope="site_group",
        site_group="华东",
        delivery_message_types=["high_risk"],
        note="测试站点组模板",
    )
    assert digest_template.delivery_site_ids == ["site_d"]
    assert digest_template.delivery_site_names == ["四号站点"]
    assert digest_template.delivery_message_types == ["high_risk"]

    digest_schedule = hub.save_ops_policy_digest_schedule(
        project_root=tmp_path,
        period_type="daily",
        hour=10,
        minute=0,
        auto_deliver=True,
        delivery_template_id=digest_template.template_id,
        now=datetime(2026, 4, 22, 9, 0, 0),
    )
    assert digest_schedule.next_run_at == "2026-04-22 10:00:00"
    assert digest_schedule.delivery_template_id == digest_template.template_id
    assert digest_schedule.delivery_template_name == "华东仅高风险投递"
    assert digest_schedule.delivery_site_group == "华东"
    assert digest_schedule.delivery_site_ids == ["site_d"]
    assert digest_schedule.delivery_site_names == ["四号站点"]
    assert digest_schedule.delivery_message_types == ["high_risk"]

    reports = hub.run_due_ops_policy_digest_schedules(project_root=tmp_path, now=datetime(2026, 4, 22, 10, 1, 0))
    assert reports and reports[0].auto_delivered is True
    assert reports[0].schedule_id == digest_schedule.schedule_id
    assert reports[0].delivery_template_name == "华东仅高风险投递"
    assert reports[0].delivery_site_group == "华东"
    assert reports[0].delivery_site_ids == ["site_d"]
    assert reports[0].delivery_message_types == ["high_risk"]
    assert reports[0].delivered_message_count == 1
    assert reports[0].summary_items and "策略执行" in reports[0].summary_items[0]
    assert "高风险命中" in "".join(reports[0].summary_items)
    digest_markdown = Path(reports[0].markdown_path).read_text(encoding="utf-8")
    assert "# 策略命中日报" in digest_markdown
    assert "## 中文建议" in digest_markdown

    saved_schedule = hub.list_ops_policy_digest_schedules(project_root=tmp_path)[0]
    assert saved_schedule.last_status == "已生成日报"
    assert saved_schedule.last_delivery_status == "已投递消息中心 1 条"

    messages = hub.list_ops_inbox_messages(project_root=tmp_path, auto_sync=False)
    digest_messages = [item for item in messages if item.source_type == "策略命中报告"]
    assert len(digest_messages) == 1
    assert {item.site_id for item in digest_messages} == {"site_d"}
    assert {item.site_name for item in digest_messages} == {"四号站点"}
    assert {item.source_id for item in digest_messages} == {
        f"{reports[0].report_id}:high_risk:site_d",
    }
    assert any(item.source_type == "策略审批" and item.source_id == approval.approval_id for item in messages)

    rule_board = hub.build_ops_policy_effect_leaderboard(project_root=tmp_path, days=7, group_by="rule")
    site_board = hub.build_ops_policy_effect_leaderboard(project_root=tmp_path, days=7, group_by="site")
    assert rule_board and rule_board[0].scope_type == "rule"
    assert rule_board[0].hit_rate > 0
    assert rule_board[0].estimated_manual_minutes_saved > 0
    assert rule_board[0].estimated_manual_minutes_saved_7d > 0
    assert rule_board[0].estimated_manual_minutes_saved_30d > 0
    assert rule_board[0].manual_minutes_delta > 0
    assert site_board and site_board[0].scope_name == "四号站点"
    assert site_board[0].estimated_manual_minutes_saved_7d > 0
    assert site_board[0].estimated_manual_minutes_saved_30d > 0
