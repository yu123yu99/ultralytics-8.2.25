from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import ops_policy_orchestration_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _rule(**kwargs):
    return SimpleNamespace(
        rule_id=kwargs.get("rule_id", "high_risk_site_auto_orchestration"),
        name=kwargs.get("name", "高风险站点自动编排"),
        enabled=kwargs.get("enabled", True),
        min_signal_count=kwargs.get("min_signal_count", 2),
        health_consecutive=kwargs.get("health_consecutive", 2),
        batch_failed_threshold=kwargs.get("batch_failed_threshold", 1),
        cooldown_minutes=kwargs.get("cooldown_minutes", 60),
        actions=kwargs.get("actions", ["生成巡检任务", "暂停站点同步", "记录周报备注"]),
        signal_sources=kwargs.get("signal_sources", ["收件箱", "健康预测", "批量任务失败"]),
        description=kwargs.get("description", "连续风险自动生成巡检任务并暂停同步。"),
    )


def _run(tmp_path, **kwargs):
    report_path = tmp_path / "policy_orchestration.md"
    report_path.write_text("# 策略编排报告\n", encoding="utf-8")
    return SimpleNamespace(
        execution_id=kwargs.get("execution_id", "policy_run_001"),
        executed_at=kwargs.get("executed_at", "2026-04-22 10:00:00"),
        rule_id=kwargs.get("rule_id", "high_risk_site_auto_orchestration"),
        rule_name=kwargs.get("rule_name", "高风险站点自动编排"),
        status=kwargs.get("status", "已执行"),
        severity=kwargs.get("severity", "高"),
        site_id=kwargs.get("site_id", "site_a"),
        site_name=kwargs.get("site_name", "一号站点"),
        matched_signal_count=kwargs.get("matched_signal_count", 3),
        matched_sources=kwargs.get(
            "matched_sources",
            [{"source_type": "健康预测", "title": "一号站点高风险", "summary": "告警上升"}],
        ),
        actions=kwargs.get(
            "actions",
            [{"name": "生成巡检任务", "status": "已执行", "detail": "巡检任务 inspection_001"}],
        ),
        summary=kwargs.get("summary", "命中 3 条信号，执行 1 个动作"),
        markdown_path=kwargs.get("markdown_path", str(report_path)),
        dry_run=kwargs.get("dry_run", False),
    )


def test_ops_policy_orchestration_page_renders_and_runs(qtbot, monkeypatch, tmp_path):
    (tmp_path / "approval_preview.md").write_text("# 审批前预演\n", encoding="utf-8")
    (tmp_path / "policy_digest.md").write_text("# 策略日报\n", encoding="utf-8")
    (tmp_path / "policy_impact.md").write_text("# 影响分析\n", encoding="utf-8")
    rules = [_rule()]
    runs = [_run(tmp_path)]
    schedules = [
        SimpleNamespace(
            schedule_id="ops_policy_schedule_default",
            enabled=True,
            interval_minutes=30,
            dry_run=False,
            next_run_at="2026-04-22 10:30:00",
            last_status="待执行",
            retry_count=0,
            max_retries=2,
            backoff_minutes=5,
            last_error="",
        )
    ]
    digest_schedules = [
        SimpleNamespace(
            schedule_id="ops_policy_digest_daily",
            period_type="daily",
            weekday=0,
            hour=9,
            minute=0,
            enabled=True,
            auto_deliver=True,
            delivery_template_id="",
            delivery_template_name="",
            delivery_site_group="",
            delivery_site_ids=["site_a"],
            delivery_site_names=["一号站点"],
            delivery_message_types=["overview", "benefit"],
            next_run_at="2026-04-22 09:00:00",
            last_status="待执行",
            last_delivery_status="未投递",
        )
    ]
    digest_templates = [
        SimpleNamespace(
            template_id="tpl_huadong_high_risk",
            name="华东高风险摘要",
            delivery_scope="site_group",
            site_group="华东",
            delivery_site_ids=["site_a"],
            delivery_site_names=["一号站点"],
            delivery_message_types=["high_risk"],
            enabled=True,
            builtin=False,
            note="只向华东站点组投递高风险摘要",
        ),
        SimpleNamespace(
            template_id="tpl_huadong_benefit",
            name="华东收益变化",
            delivery_scope="site_group",
            site_group="华东",
            delivery_site_ids=["site_a"],
            delivery_site_names=["一号站点"],
            delivery_message_types=["benefit"],
            enabled=True,
            builtin=True,
            note="只向华东站点组投递收益变化",
        ),
    ]
    simulations = [
        SimpleNamespace(
            simulation_id="sim_001",
            generated_at="2026-04-22 10:00:00",
            rule_name="高风险站点自动编排",
            site_name="一号站点",
            would_trigger=True,
            cooldown_blocked=False,
            matched_signal_count=2,
            summary="预计触发巡检任务",
        )
    ]
    rollbacks = []
    approval_previews = [
        SimpleNamespace(
            preview_id="preview_001",
            generated_at="2026-04-22 10:02:00",
            rule_name="高风险站点自动编排",
            site_name="一号站点",
            approval_required=True,
            blockers=[],
            markdown_path=str(tmp_path / "approval_preview.md"),
        )
    ]
    approvals = [
        SimpleNamespace(
            approval_id="approval_001",
            created_at="2026-04-22 10:02:30",
            updated_at="2026-04-22 10:02:30",
            preview_id="preview_001",
            rule_id="high_risk_site_auto_orchestration",
            rule_name="高风险站点自动编排",
            site_id="site_a",
            site_name="一号站点",
            status="待审批",
            note="先巡检再执行",
            conclusion="建议执行",
            summary="高风险站点自动编排 / 一号站点 / 建议审批",
            execution_summary="尚未执行",
            report_path=str(tmp_path / "approval_preview.md"),
            decision_log=["2026-04-22 10:02:30 创建审批单：GUI"],
        )
    ]
    digests = [
        SimpleNamespace(
            report_id="digest_001",
            generated_at="2026-04-22 10:03:00",
            period_type="daily",
            total_runs=1,
            high_risk_count=1,
            estimated_manual_minutes_saved=35,
            delivery_template_id="",
            delivery_template_name="",
            delivery_site_group="",
            delivery_site_ids=["site_a"],
            delivery_site_names=["一号站点"],
            delivery_message_types=["overview", "benefit"],
            delivered_message_count=2,
            markdown_path=str(tmp_path / "policy_digest.md"),
        )
    ]
    impact_analyses = [
        SimpleNamespace(
            analysis_id="impact_001",
            generated_at="2026-04-22 10:04:00",
            days=30,
            executed_count=1,
            high_risk_handled=1,
            estimated_manual_minutes_saved=35,
            estimated_risk_reduction=18.5,
            markdown_path=str(tmp_path / "policy_impact.md"),
        )
    ]
    rule_leaderboard = [
        SimpleNamespace(
            scope_type="rule",
            scope_id="high_risk_site_auto_orchestration",
            scope_name="高风险站点自动编排",
            hit_rate=62.5,
            failure_rate=10.0,
            estimated_manual_minutes_saved=80,
            estimated_manual_minutes_saved_7d=50,
            estimated_manual_minutes_saved_30d=80,
            manual_minutes_delta=20,
            hit_rate_7d=68.0,
            hit_rate_30d=62.5,
            hit_rate_delta=8.0,
            failure_rate_7d=6.0,
            failure_rate_30d=10.0,
            failure_rate_delta=-4.0,
            rollback_count=1,
            rollback_count_30d=1,
            high_risk_count=3,
            last_run_at="2026-04-22 10:00:00",
        )
    ]
    site_leaderboard = [
        SimpleNamespace(
            scope_type="site",
            scope_id="site_a",
            scope_name="一号站点",
            hit_rate=55.0,
            failure_rate=5.0,
            estimated_manual_minutes_saved=60,
            estimated_manual_minutes_saved_7d=40,
            estimated_manual_minutes_saved_30d=60,
            manual_minutes_delta=12,
            hit_rate_7d=58.0,
            hit_rate_30d=55.0,
            hit_rate_delta=6.0,
            failure_rate_7d=3.0,
            failure_rate_30d=5.0,
            failure_rate_delta=-1.0,
            rollback_count=0,
            rollback_count_30d=0,
            high_risk_count=2,
            last_run_at="2026-04-22 10:00:00",
        )
    ]
    trend = SimpleNamespace(
        active_paused_site_count=1,
        schedule_count=1,
        suggestions=["仍有 1 个站点处于策略编排暂停同步状态。"],
        daily_rows=[
            {"date": "2026-04-22", "total": 1, "executed": 1, "dry_run": 0, "high": 1, "rollbacks": 0},
        ],
    )
    flow_snapshot = SimpleNamespace(
        summary="策略“高风险站点自动编排”当前流程状态：条件满足，可执行动作；审批状态：建议审批；重点站点：一号站点。",
        nodes=[
            SimpleNamespace(stage="信号采集", title="收件箱 / 健康预测 / 批量任务 / 上线观察", status="最近命中 3 条信号", description="聚合高优先级信号"),
            SimpleNamespace(stage="规则判断", title="信号阈值 / 连续命中 / 关键字观察", status="条件满足，可执行动作", description="满足 2 类信号"),
            SimpleNamespace(stage="动作编排", title="巡检 / 工单 / 暂停同步 / 日报备注", status="建议执行 3 个动作", description="生成巡检任务、暂停站点同步"),
            SimpleNamespace(stage="审批联动", title="审批预演 / 审批单 / 执行留痕", status="建议审批", description="高影响动作先审批"),
            SimpleNamespace(stage="回滚复盘", title="回滚建议 / 复盘 / 周报沉淀", status="暂无回滚记录", description="持续观察结果"),
        ],
        suggestions=["建议先生成审批单，再执行高影响动作。"],
    )
    notifications = []
    executed = []
    opened_paths = []

    def _run_orchestration(**kwargs):
        executed.append(kwargs)
        new_run = _run(
            tmp_path,
            execution_id="policy_run_002",
            status="预演" if kwargs.get("dry_run") else "已执行",
            summary="预演命中 2 条信号" if kwargs.get("dry_run") else "执行命中 2 条信号",
            dry_run=kwargs.get("dry_run", False),
        )
        runs.insert(0, new_run)
        return [new_run]

    def _upsert_rule(payload, **kwargs):
        saved = _rule(**payload)
        rules[:] = [item for item in rules if item.rule_id != saved.rule_id]
        rules.insert(0, saved)
        return saved

    def _save_schedule(**kwargs):
        saved = SimpleNamespace(
            schedule_id="ops_policy_schedule_default",
            enabled=kwargs.get("enabled", True),
            interval_minutes=kwargs.get("interval_minutes", 30),
            dry_run=kwargs.get("dry_run", False),
            next_run_at="2026-04-22 11:00:00",
            last_status="待执行",
            retry_count=0,
            max_retries=kwargs.get("max_retries", 2),
            backoff_minutes=kwargs.get("backoff_minutes", 5),
            last_error="",
        )
        schedules[:] = [saved]
        return saved

    def _save_digest_schedule(**kwargs):
        template_id = kwargs.get("delivery_template_id", "")
        template = next((item for item in digest_templates if item.template_id == template_id), None)
        delivery_site_group = kwargs.get("delivery_site_group", "")
        delivery_site_ids = list(kwargs.get("delivery_site_ids", []))
        delivery_site_names = ["一号站点" if item == "site_a" else item for item in delivery_site_ids]
        delivery_message_types = list(kwargs.get("delivery_message_types", ["overview"]))
        if template is not None:
            delivery_site_group = template.site_group
            delivery_site_ids = list(template.delivery_site_ids)
            delivery_site_names = list(template.delivery_site_names)
            delivery_message_types = list(template.delivery_message_types)
        saved = SimpleNamespace(
            schedule_id="ops_policy_digest_daily",
            period_type=kwargs.get("period_type", "daily"),
            weekday=kwargs.get("weekday", 0),
            hour=kwargs.get("hour", 9),
            minute=kwargs.get("minute", 0),
            enabled=kwargs.get("enabled", True),
            auto_deliver=kwargs.get("auto_deliver", True),
            delivery_template_id=template_id,
            delivery_template_name=getattr(template, "name", ""),
            delivery_site_group=delivery_site_group,
            delivery_site_ids=delivery_site_ids,
            delivery_site_names=delivery_site_names,
            delivery_message_types=delivery_message_types,
            next_run_at="2026-04-22 12:00:00",
            last_status="待执行",
            last_delivery_status="未投递",
        )
        digest_schedules[:] = [saved]
        return saved

    def _save_digest_template(**kwargs):
        scope = kwargs.get("delivery_scope", "all")
        site_group = kwargs.get("site_group", "")
        delivery_site_ids = list(kwargs.get("delivery_site_ids", []))
        delivery_site_names = ["一号站点" if item == "site_a" else item for item in delivery_site_ids]
        if scope == "site_group" and site_group == "华东":
            delivery_site_ids = ["site_a"]
            delivery_site_names = ["一号站点"]
        record = SimpleNamespace(
            template_id="tpl_saved_huadong_high_risk",
            name=kwargs.get("name", "华东高风险摘要模板"),
            delivery_scope=scope,
            site_group=site_group,
            delivery_site_ids=delivery_site_ids,
            delivery_site_names=delivery_site_names,
            delivery_message_types=list(kwargs.get("delivery_message_types", ["overview"])),
            enabled=kwargs.get("enabled", True),
            builtin=False,
            note=kwargs.get("note", ""),
        )
        digest_templates[:] = [record, *[item for item in digest_templates if item.template_id != record.template_id]]
        return record

    def _simulate(**kwargs):
        record = SimpleNamespace(
            simulation_id="sim_002",
            generated_at="2026-04-22 10:10:00",
            rule_name="站点连续告警自动巡检",
            site_name="一号站点",
            would_trigger=True,
            cooldown_blocked=False,
            matched_signal_count=3,
            summary="模拟命中 3 条信号",
        )
        simulations.insert(0, record)
        return [record]

    def _preview(**kwargs):
        path = tmp_path / "approval_preview_002.md"
        path.write_text("# 审批前预演 002\n", encoding="utf-8")
        record = SimpleNamespace(
            preview_id="preview_002",
            generated_at="2026-04-22 10:13:00",
            rule_name="站点连续告警自动巡检",
            site_name="一号站点",
            approval_required=True,
            blockers=[],
            markdown_path=str(path),
        )
        approval_previews.insert(0, record)
        return [record]

    def _digest(**kwargs):
        path = tmp_path / "policy_digest_002.md"
        path.write_text("# 策略日报 002\n", encoding="utf-8")
        record = SimpleNamespace(
            report_id="digest_002",
            generated_at="2026-04-22 10:14:00",
            period_type=kwargs.get("period_type", "daily"),
            total_runs=2,
            high_risk_count=1,
            estimated_manual_minutes_saved=55,
            delivery_site_ids=["site_a"],
            delivery_site_names=["一号站点"],
            delivery_message_types=["overview", "benefit"],
            delivered_message_count=2,
            markdown_path=str(path),
        )
        digests.insert(0, record)
        return record

    def _run_due_digest_schedules(**kwargs):
        path = tmp_path / "policy_digest_schedule_001.md"
        path.write_text("# 策略周报自动排程\n", encoding="utf-8")
        delivery_site_ids = list(getattr(digest_schedules[0], "delivery_site_ids", []) or [])
        delivery_site_names = list(getattr(digest_schedules[0], "delivery_site_names", []) or [])
        delivery_message_types = list(getattr(digest_schedules[0], "delivery_message_types", []) or ["overview"])
        record = SimpleNamespace(
            report_id="digest_schedule_001",
            generated_at="2026-04-22 11:00:00",
            period_type="weekly",
            total_runs=3,
            high_risk_count=1,
            estimated_manual_minutes_saved=75,
            markdown_path=str(path),
            auto_delivered=True,
            schedule_id="ops_policy_digest_daily",
            delivery_template_id=getattr(digest_schedules[0], "delivery_template_id", ""),
            delivery_template_name=getattr(digest_schedules[0], "delivery_template_name", ""),
            delivery_site_group=getattr(digest_schedules[0], "delivery_site_group", ""),
            delivery_site_ids=delivery_site_ids,
            delivery_site_names=delivery_site_names,
            delivery_message_types=delivery_message_types,
            delivered_message_count=len(delivery_message_types),
        )
        digests.insert(0, record)
        digest_schedules[0] = SimpleNamespace(
            **{
                **digest_schedules[0].__dict__,
                "last_status": "已生成周报",
                "last_delivery_status": f"已投递消息中心 {len(delivery_message_types)} 条",
            }
        )
        return [record]

    def _impact(**kwargs):
        path = tmp_path / "policy_impact_002.md"
        path.write_text("# 影响分析 002\n", encoding="utf-8")
        record = SimpleNamespace(
            analysis_id="impact_002",
            generated_at="2026-04-22 10:15:00",
            days=30,
            executed_count=2,
            high_risk_handled=1,
            estimated_manual_minutes_saved=55,
            estimated_risk_reduction=26.0,
            markdown_path=str(path),
        )
        impact_analyses.insert(0, record)
        return record

    def _release_pause(**kwargs):
        record = SimpleNamespace(
            rollback_id="rollback_release",
            rolled_back_at="2026-04-22 10:11:00",
            rollback_type="解除暂停同步",
            status="已执行",
            site_name="一号站点",
            affected_site_ids=["site_a"],
            summary="已解除 1 个站点的策略编排暂停同步标记。",
        )
        rollbacks.insert(0, record)
        return record

    def _rollback_execution(*args, **kwargs):
        record = SimpleNamespace(
            rollback_id="rollback_exec",
            rolled_back_at="2026-04-22 10:12:00",
            rollback_type="执行回滚",
            status="已执行",
            site_name="一号站点",
            affected_site_ids=["site_a"],
            summary="策略执行已完成回滚复盘。",
        )
        rollbacks.insert(0, record)
        return record

    def _create_approval(preview_id, **kwargs):
        path = tmp_path / "policy_approval_002.md"
        path.write_text("# 策略审批单 002\n", encoding="utf-8")
        record = SimpleNamespace(
            approval_id="approval_002",
            created_at="2026-04-22 10:16:00",
            updated_at="2026-04-22 10:16:00",
            preview_id=preview_id,
            rule_id="site_alert_auto_inspection",
            rule_name="站点连续告警自动巡检",
            site_id="site_a",
            site_name="一号站点",
            status="待审批",
            note=kwargs.get("note", ""),
            conclusion=kwargs.get("conclusion", ""),
            summary="站点连续告警自动巡检 / 一号站点 / 待审批",
            execution_summary="尚未执行",
            report_path=str(path),
            decision_log=["2026-04-22 10:16:00 创建审批单：GUI"],
        )
        approvals.insert(0, record)
        return record

    def _approve_approval(approval_id, **kwargs):
        path = tmp_path / "policy_approval_002.md"
        record = SimpleNamespace(
            approval_id=approval_id,
            created_at="2026-04-22 10:16:00",
            updated_at="2026-04-22 10:17:00",
            preview_id="preview_002",
            rule_id="site_alert_auto_inspection",
            rule_name="站点连续告警自动巡检",
            site_id="site_a",
            site_name="一号站点",
            status="已执行",
            note=kwargs.get("note", ""),
            conclusion=kwargs.get("conclusion", ""),
            summary="站点连续告警自动巡检 / 一号站点 / 已执行",
            execution_summary="审批通过后已执行 1 次策略动作",
            report_path=str(path),
            execution_id="policy_run_approval_001",
            decision_log=["2026-04-22 10:17:00 审批通过：GUI"],
        )
        approvals[:] = [record]
        return record

    def _reject_approval(approval_id, **kwargs):
        path = tmp_path / "policy_approval_003.md"
        path.write_text("# 策略审批单 003\n", encoding="utf-8")
        record = SimpleNamespace(
            approval_id=approval_id,
            created_at="2026-04-22 10:16:00",
            updated_at="2026-04-22 10:18:00",
            preview_id="preview_002",
            rule_id="site_alert_auto_inspection",
            rule_name="站点连续告警自动巡检",
            site_id="site_a",
            site_name="一号站点",
            status="已驳回",
            note="暂不执行",
            conclusion=kwargs.get("reason", ""),
            summary="站点连续告警自动巡检 / 一号站点 / 已驳回",
            execution_summary="未执行",
            report_path=str(path),
            decision_log=["2026-04-22 10:18:00 驳回审批：GUI"],
        )
        approvals[:] = [record]
        return record

    monkeypatch.setattr(page_module, "list_ops_policy_rules", lambda **kwargs: list(rules))
    monkeypatch.setattr(page_module, "list_ops_policy_orchestration_runs", lambda **kwargs: list(runs))
    monkeypatch.setattr(page_module, "list_ops_policy_schedules", lambda **kwargs: list(schedules))
    monkeypatch.setattr(page_module, "list_ops_policy_digest_delivery_templates", lambda **kwargs: list(digest_templates))
    monkeypatch.setattr(page_module, "list_ops_policy_digest_schedules", lambda **kwargs: list(digest_schedules))
    monkeypatch.setattr(page_module, "list_ops_policy_simulations", lambda **kwargs: list(simulations))
    monkeypatch.setattr(page_module, "list_ops_policy_rollbacks", lambda **kwargs: list(rollbacks))
    monkeypatch.setattr(page_module, "list_ops_policy_approval_previews", lambda **kwargs: list(approval_previews))
    monkeypatch.setattr(page_module, "list_ops_policy_approvals", lambda **kwargs: list(approvals))
    monkeypatch.setattr(page_module, "list_ops_policy_digest_reports", lambda **kwargs: list(digests))
    monkeypatch.setattr(page_module, "list_ops_policy_impact_analyses", lambda **kwargs: list(impact_analyses))
    monkeypatch.setattr(page_module, "build_ops_policy_effect_leaderboard", lambda **kwargs: list(rule_leaderboard if kwargs.get("group_by") == "rule" else site_leaderboard))
    monkeypatch.setattr(page_module, "build_ops_policy_trend_snapshot", lambda **kwargs: trend)
    monkeypatch.setattr(page_module, "build_ops_policy_impact_analysis", _impact)
    monkeypatch.setattr(page_module, "build_ops_policy_flow_snapshot", lambda **kwargs: flow_snapshot)
    monkeypatch.setattr(page_module, "run_ops_policy_orchestration", _run_orchestration)
    monkeypatch.setattr(page_module, "upsert_ops_policy_rule", _upsert_rule)
    monkeypatch.setattr(page_module, "save_ops_policy_schedule", _save_schedule)
    monkeypatch.setattr(page_module, "save_ops_policy_digest_delivery_template", _save_digest_template)
    monkeypatch.setattr(page_module, "save_ops_policy_digest_schedule", _save_digest_schedule)
    monkeypatch.setattr(page_module, "run_due_ops_policy_digest_schedules", _run_due_digest_schedules)
    monkeypatch.setattr(page_module, "run_due_ops_policy_schedules", lambda **kwargs: list(schedules))
    monkeypatch.setattr(page_module, "simulate_ops_policy_orchestration", _simulate)
    monkeypatch.setattr(page_module, "preview_ops_policy_actions_for_approval", _preview)
    monkeypatch.setattr(page_module, "create_ops_policy_approval_from_preview", _create_approval)
    monkeypatch.setattr(page_module, "approve_ops_policy_approval", _approve_approval)
    monkeypatch.setattr(page_module, "reject_ops_policy_approval", _reject_approval)
    monkeypatch.setattr(page_module, "generate_ops_policy_hit_digest_report", _digest)
    monkeypatch.setattr(page_module, "release_ops_policy_sync_pause", _release_pause)
    monkeypatch.setattr(page_module, "rollback_ops_policy_execution", _rollback_execution)
    monkeypatch.setattr(
        page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_paths.append(url.toLocalFile()) or True),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.OpsPolicyOrchestrationPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._rule_table.rowCount() == 1
    assert page._run_table.rowCount() == 1
    assert page._rule_table.item(0, 0).text() == "高风险站点自动编排"
    assert page._run_table.item(0, 4).text() == "一号站点"
    assert page._schedule_table.rowCount() == 1
    assert page._schedule_table.item(0, 6).text() == "0/2"
    assert page._digest_schedule_table.rowCount() == 1
    assert page._digest_template_combo.findData("tpl_huadong_high_risk") >= 0
    assert page._digest_template_combo.findData("tpl_huadong_benefit") >= 0
    assert page._digest_schedule_table.item(0, 5).text() == "手动配置"
    assert page._digest_schedule_table.item(0, 6).text() == "一号站点"
    assert page._digest_schedule_table.item(0, 7).text() == "总览、收益变化"
    assert page._simulation_table.rowCount() == 1
    assert page._approval_preview_table.rowCount() == 1
    assert page._approval_table.rowCount() == 1
    assert page._digest_table.rowCount() == 1
    assert page._rule_leaderboard_table.rowCount() == 1
    assert page._site_leaderboard_table.rowCount() == 1
    assert page._rule_leaderboard_table.item(0, 3).text() == "50 分钟"
    assert page._rule_leaderboard_table.item(0, 4).text() == "80 分钟"
    assert page._rule_leaderboard_table.item(0, 5).text() == "+20 分钟"
    assert page._impact_table.rowCount() == 1
    assert page._trend_table.item(0, 0).text() == "2026-04-22"
    assert page._flow_table.rowCount() == 5
    assert "条件满足，可执行动作" in page._flow_summary_lbl.text()
    assert "运维自动策略编排说明" in page._detail_text.toPlainText()

    page._rule_name_edit.setText("站点连续告警自动巡检")
    page._min_signal_spin.setValue(3)
    page._sources_edit.setText("健康预测、批量任务失败")
    page._actions_edit.setText("生成巡检任务、记录周报备注")
    page._save_as_new_rule()
    assert page._rule_table.rowCount() == 2
    assert page._rule_table.item(0, 0).text() == "站点连续告警自动巡检"
    assert page._rule_table.item(0, 2).text() == "3"
    assert rules[0].signal_sources == ["健康预测", "批量任务失败"]
    assert notifications[-1][0].startswith("策略已保存")

    page._schedule_interval_spin.setValue(45)
    page._schedule_max_retries_spin.setValue(3)
    page._schedule_backoff_spin.setValue(7)
    page._save_schedule()
    assert schedules[0].interval_minutes == 45
    assert schedules[0].max_retries == 3
    assert schedules[0].backoff_minutes == 7
    assert notifications[-1][0].startswith("自动运行排程已保存")

    page._digest_period_combo.setCurrentIndex(1)
    page._digest_weekday_combo.setCurrentIndex(2)
    page._digest_hour_spin.setValue(11)
    page._digest_minute_spin.setValue(30)
    page._digest_template_name_edit.setText("华东高风险摘要模板")
    page._digest_delivery_scope_combo.setCurrentIndex(page._digest_delivery_scope_combo.findData("site_group"))
    page._digest_delivery_sites_edit.setText("华东")
    page._digest_message_overview_check.setChecked(False)
    page._digest_message_high_risk_check.setChecked(True)
    page._digest_message_benefit_check.setChecked(False)
    page._save_digest_delivery_template()
    assert digest_templates[0].name == "华东高风险摘要模板"
    assert digest_templates[0].delivery_scope == "site_group"
    assert digest_templates[0].site_group == "华东"
    assert digest_templates[0].delivery_site_ids == ["site_a"]
    assert digest_templates[0].delivery_message_types == ["high_risk"]
    assert page._digest_template_combo.currentData() == "tpl_saved_huadong_high_risk"
    assert notifications[-1][0].startswith("投递模板已保存")

    page._save_digest_schedule()
    assert digest_schedules[0].period_type == "weekly"
    assert digest_schedules[0].hour == 11
    assert digest_schedules[0].minute == 30
    assert digest_schedules[0].delivery_template_id == "tpl_saved_huadong_high_risk"
    assert digest_schedules[0].delivery_template_name == "华东高风险摘要模板"
    assert digest_schedules[0].delivery_site_group == "华东"
    assert digest_schedules[0].delivery_site_ids == ["site_a"]
    assert digest_schedules[0].delivery_message_types == ["high_risk"]
    assert page._digest_schedule_table.item(0, 5).text() == "华东高风险摘要模板"
    assert page._digest_schedule_table.item(0, 6).text() == "站点组 华东：一号站点"
    assert page._digest_schedule_table.item(0, 7).text() == "高风险摘要"
    assert notifications[-1][0].startswith("策略周报自动排程已保存")

    page._simulate_orchestration()
    assert page._simulation_table.item(0, 0).text() == "站点连续告警自动巡检"
    assert notifications[-1][0].startswith("策略命中模拟完成")

    page._preview_for_approval()
    assert page._approval_preview_table.item(0, 3).text() == "建议审批"
    assert "审批前预演" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("审批前预演完成")
    page._approval_preview_table.selectRow(0)
    page._open_last_report()
    assert opened_paths[-1].endswith("approval_preview_002.md")

    page._approval_note_edit.setText("先执行巡检")
    page._approval_conclusion_edit.setText("同意执行")
    page._create_approval_from_preview()
    assert page._approval_table.item(0, 3).text() == "待审批"
    assert "策略审批单" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("策略审批单已创建")

    page._approval_table.selectRow(0)
    page._approve_selected_approval()
    assert page._approval_table.item(0, 3).text() == "已执行"
    assert "审批通过后已执行 1 次策略动作" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("策略审批已完成")

    page._generate_policy_digest("daily")
    assert page._digest_table.item(0, 1).text() == "日报"
    assert "策略命中报告" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("策略命中日报已生成")
    page._digest_table.selectRow(0)
    page._open_last_report()
    assert opened_paths[-1].endswith("policy_digest_002.md")

    page._refresh_impact_analysis()
    assert page._impact_table.item(0, 3).text() == "55 分钟"
    assert "策略影响" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("策略影响分析已生成")
    page._impact_table.selectRow(0)
    page._open_last_report()
    assert opened_paths[-1].endswith("policy_impact_002.md")

    page._run_due_digest_schedules()
    assert page._digest_table.item(0, 1).text() == "周报"
    assert "投递模板：华东高风险摘要模板" in page._detail_text.toPlainText()
    assert "已投递消息：1 条" in page._detail_text.toPlainText()
    assert notifications[-1][0] == "策略报告排程执行完成：生成 1 份，投递消息中心 1 条。"
    assert page._rule_leaderboard_table.item(0, 1).text() == "62.5%"
    assert page._site_leaderboard_table.item(0, 0).text() == "一号站点"

    page._dry_run_orchestration()
    assert executed[-1]["dry_run"] is True
    assert page._run_table.item(0, 2).text() == "预演"
    assert notifications[-1][0].startswith("策略编排预演完成")

    page._run_orchestration()
    assert executed[-1]["dry_run"] is False
    assert page._run_table.item(0, 2).text() == "已执行"
    assert notifications[-1][0].startswith("策略编排执行完成")

    page._release_selected_site_pause()
    assert page._rollback_table.item(0, 1).text() == "解除暂停同步"
    assert notifications[-1][0].startswith("已解除")

    page._rollback_selected_execution()
    assert page._rollback_table.item(0, 1).text() == "执行回滚"
    assert notifications[-1][0].startswith("策略执行已完成回滚复盘")


def test_ops_policy_orchestration_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "ops_governance_hub" in nav._buttons
    assert "ops_policy_orchestration" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_policy_orchestration" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_policy_orchestration") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_policy_orchestration"},
    )
