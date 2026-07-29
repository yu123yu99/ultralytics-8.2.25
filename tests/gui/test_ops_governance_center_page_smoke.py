from types import SimpleNamespace

from PySide6.QtWidgets import QLabel, QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets import ops_governance_center_page as page_module


def test_dashboard_clears_cards_missing_from_latest_snapshot(qtbot):
    labels = {}
    for key in ("sqlite", "issues", "changes", "review", "hotwords"):
        row = (QLabel("旧标题"), QLabel("99"), QLabel("旧说明"))
        for label in row:
            qtbot.addWidget(label)
        labels[key] = row
    page = SimpleNamespace(_dashboard_labels=labels)
    dashboard = SimpleNamespace(cards=[{"标题": "SQLite", "数值": "1", "说明": "正常"}])

    page_module.OpsGovernanceCenterPage._fill_dashboard(page, dashboard)

    assert [label.text() for label in labels["sqlite"]] == ["SQLite", "1", "正常"]
    for key in ("issues", "changes", "review", "hotwords"):
        assert [label.text() for label in labels[key]] == ["暂无统计", "-", "本次刷新未返回数据。"]


def test_ops_governance_center_page_renders_and_runs_actions(qtbot, monkeypatch, tmp_path):
    calls = {
        "sync": 0,
        "search": 0,
        "export": 0,
        "template": 0,
        "apply_template": 0,
        "impact": 0,
        "approval": 0,
        "approve": 0,
        "fix": 0,
        "preview": 0,
        "action": 0,
        "gov_report": 0,
        "compress": 0,
        "review": 0,
        "backup": 0,
        "inspection": 0,
        "save_inspection": 0,
        "health": 0,
        "repair": 0,
        "sla": 0,
        "cold_preview": 0,
        "cold_restore": 0,
        "trend": 0,
        "safety_preview": 0,
        "safety_exec": 0,
        "kb_refresh": 0,
        "kb_search": 0,
        "root_cause": 0,
        "save_sub": 0,
        "dispatch": 0,
        "capacity": 0,
        "assets": 0,
    }

    snapshot = SimpleNamespace(
        record_count=18,
        indexed_modules=6,
        generated_at="2026-04-23 16:00:00",
        db_path=str(tmp_path / "ops.sqlite3"),
        markdown_path=str(tmp_path / "ledger.md"),
    )
    impact = SimpleNamespace(
        report_id="impact_001",
        generated_at="2026-04-23 16:01:00",
        change_type="model_default_switch",
        target="release.pt",
        risk_level="中",
        summary="预计影响站点 1 个、摄像头 2 路。",
        suggestions=["先灰度验证。"],
        markdown_path=str(tmp_path / "impact.md"),
    )
    fix_run = SimpleNamespace(
        run_id="fix_001",
        generated_at="2026-04-23 16:02:00",
        issue_count=1,
        high_count=1,
        fixed_count=1,
        markdown_path=str(tmp_path / "fix.md"),
        suggestions=["优先处理高风险。"],
        issues=[
            {
                "issue_id": "issue_001",
                "severity": "高",
                "category": "模型路径",
                "title": "摄像头模型缺失",
                "status": "待处理",
                "summary": "模型不存在。",
                "suggestion": "重新选择模型。",
            }
        ],
    )
    approval = SimpleNamespace(
        approval_id="approval_001",
        created_at="2026-04-23 16:01:30",
        updated_at="2026-04-23 16:01:30",
        impact_report_id="impact_001",
        change_type="model_default_switch",
        target="release.pt",
        risk_level="中",
        status="待审批",
        preview_summary="预计影响站点 1 个、摄像头 2 路。",
        execution_summary="",
        review_report_id="",
        markdown_path=str(tmp_path / "approval.md"),
        decision_log=["创建审批单"],
        suggestions=["先灰度验证。"],
    )
    action = SimpleNamespace(
        action_key="create_ticket",
        issue_id="issue_001",
        title="创建处置工单",
        category="模型路径",
        severity="高",
        requires_confirmation=False,
        summary="模型不存在。",
        suggestion="创建工单跟踪。",
        reference_path="",
    )
    template = SimpleNamespace(
        template_id="template_001",
        name="高风险工单模板",
        query="安全帽",
        filters={"modules": ["告警工单"], "status": "待处理", "risk_level": "高"},
        use_count=0,
        group_name="高风险工单",
        shared=True,
    )
    metric = SimpleNamespace(
        metric_id="metric_001",
        finished_at="2026-04-23 16:04:00",
        mode="增量",
        status="成功",
        reason="GUI 启动",
        duration_ms=12.5,
        changed_file_count=1,
        scanned_file_count=3,
        record_count=18,
        db_size_bytes=4096,
        error="",
        markdown_path=str(tmp_path / "ledger.md"),
    )
    slow_query = SimpleNamespace(
        query_id="slow_001",
        created_at="2026-04-23 16:04:10",
        query="安全帽",
        duration_ms=350.0,
        result_count=1,
        threshold_ms=300.0,
        filters={"modules": ["告警工单"]},
        summary="查询耗时 350.0 ms，结果 1 条。",
    )
    inspection = SimpleNamespace(
        run_id="inspection_001",
        generated_at="2026-04-23 16:06:00",
        risk_level="中",
        status="已完成",
        report_id="governance_001",
        markdown_path=str(tmp_path / "governance.md"),
        summary="治理巡检完成。",
        issue_count=1,
        slow_query_count=1,
        failed_sync_count=0,
        pending_approval_count=1,
        inbox_message_id="msg_001",
        suggestions=["当天完成复核。"],
    )
    health = SimpleNamespace(
        advice_id="health_001",
        generated_at="2026-04-23 16:06:30",
        status="关注",
        risk_level="中",
        slow_query_count=1,
        failed_sync_count=0,
        avg_sync_duration_ms=220.0,
        db_size_bytes=4096,
        record_count=18,
        recommended_actions=["压缩 SQLite。"],
        summary="SQLite 索引需要关注。",
        markdown_path=str(tmp_path / "health.md"),
    )
    repair = SimpleNamespace(
        repair_id="repair_001",
        created_at="2026-04-23 16:07:00",
        status="已完成",
        summary="SQLite 索引维护完成。",
        markdown_path=str(tmp_path / "repair.md"),
    )
    sla = SimpleNamespace(
        reminder_id="sla_001",
        created_at="2026-04-23 16:07:30",
        approval_id="approval_001",
        due_at="2026-04-23 18:00:00",
        severity="高",
        title="审批超时未处理",
        summary="审批 SLA 已超时。",
        markdown_path=str(tmp_path / "sla.md"),
        suggestions=["进入配置审批详情页处理。"],
    )
    cold_preview = SimpleNamespace(
        preview_id="cold_001",
        generated_at="2026-04-23 16:08:00",
        keyword="old",
        month="2026-01",
        restore_dir=str(tmp_path / "restore"),
        item_count=1,
        items=[{"path": "history/old.json"}],
        warnings=["不会覆盖热层。"],
        summary="命中 1 个冷数据文件。",
        markdown_path=str(tmp_path / "cold.md"),
    )
    cold_restore = SimpleNamespace(
        restore_id="restore_001",
        restored_at="2026-04-23 16:08:30",
        restore_dir=str(tmp_path / "restored"),
        restored_file_count=1,
        skipped_file_count=0,
        summary="已恢复 1 个冷数据文件。",
        markdown_path=str(tmp_path / "restore.md"),
    )
    trend = SimpleNamespace(
        trend_id="trend_001",
        generated_at="2026-04-23 16:09:00",
        days=7,
        points=[
            {
                "date": "2026-04-23",
                "avg_sync_duration_ms": 12.5,
                "slow_query_count": 1,
                "failed_sync_count": 0,
                "pending_approval_count": 1,
                "compression_bytes": 1024,
            }
        ],
        summary="近 7 天治理趋势稳定。",
        markdown_path=str(tmp_path / "trend.md"),
    )
    safety_preview = SimpleNamespace(
        preview_id="safety_preview_001",
        generated_at="2026-04-23 16:10:00",
        action_key="quick_fix_auto",
        title="执行安全自动修复",
        target="cam_001",
        risk_score=68.0,
        risk_level="高",
        requires_confirmation=True,
        impacted_items=[{"类型": "现场问题", "对象": "快速修复清单", "影响": "1 项"}],
        warnings=["需要确认。"],
        suggestions=["先预演再执行。"],
        markdown_path=str(tmp_path / "safety_preview.md"),
    )
    safety_exec = SimpleNamespace(
        execution_id="safety_exec_001",
        executed_at="2026-04-23 16:10:30",
        preview_id="safety_preview_001",
        action_key="quick_fix_auto",
        title="执行安全自动修复",
        status="等待人工确认",
        confirmed=False,
        risk_score=68.0,
        risk_level="高",
        summary="需要人工确认。",
        report_path=str(tmp_path / "safety_exec.md"),
        markdown_path=str(tmp_path / "safety_exec.md"),
    )
    article = SimpleNamespace(
        article_id="kb_001",
        updated_at="2026-04-23 16:11:00",
        category="SQLite",
        issue_type="慢查询",
        title="SQLite 搜索变慢",
        symptoms=["慢查询增多"],
        causes=["索引膨胀"],
        steps=["运行索引健康分析", "执行安全阀自修复"],
        tags=["SQLite", "慢查询"],
    )
    root_cause = SimpleNamespace(
        graph_id="root_001",
        generated_at="2026-04-23 16:12:00",
        risk_level="中",
        nodes=[{"id": "n1"}],
        edges=[{"from": "n1", "to": "n2"}],
        summary="根因图生成完成。",
        suggestions=["优先排查高风险节点。"],
        markdown_path=str(tmp_path / "root.md"),
    )
    distribution = SimpleNamespace(
        distribution_id="dist_001",
        delivered_at="2026-04-23 16:13:00",
        subscription_name="默认报告订阅",
        report_type="治理日报",
        status="已分发",
        target_scope="全部站点 / 全部风险",
        summary="已分发治理日报。",
        report_path=str(tmp_path / "governance.md"),
    )
    subscription = SimpleNamespace(name="默认报告订阅", report_types=["治理日报"])
    capacity = SimpleNamespace(
        forecast_id="capacity_001",
        generated_at="2026-04-23 16:14:00",
        risk_level="低",
        total_bytes=1024,
        avg_daily_growth_bytes=64,
        predicted_30d_bytes=4096,
        recommended_retention_days=45,
        recommended_maintenance_hour=3,
        summary="容量风险较低。",
        suggestions=["保持每日维护。"],
        markdown_path=str(tmp_path / "capacity.md"),
    )
    asset = SimpleNamespace(
        asset_id="asset_001",
        asset_type="摄像头",
        asset_key="cam_001",
        asset_name="一号摄像头",
        status="启用",
        version="",
        source="camera_policy",
        relation_keys=["release.pt"],
        updated_at="2026-04-23 16:15:00",
        summary="绑定模型 release.pt。",
    )
    review = SimpleNamespace(
        report_id="review_001",
        generated_at="2026-04-23 16:03:00",
        model_path="release.pt",
        verdict="上线效果整体可保留",
        keep_recommendation="建议保留当前版本",
        fps_delta=1.2,
        alert_delta=-2,
        risk_score=8.0,
        suggestions=["继续观察。"],
        markdown_path=str(tmp_path / "review.md"),
    )
    dashboard = SimpleNamespace(
        cards=[
            {"标题": "SQLite 记录数", "数值": 18, "说明": "覆盖 6 个模块"},
            {"标题": "待办问题", "数值": 1, "说明": "高风险 1 个"},
            {"标题": "高风险变更", "数值": 0, "说明": "来自影响预估和待审批单"},
            {"标题": "最近复盘", "数值": "上线效果整体可保留", "说明": "建议保留当前版本"},
            {"标题": "搜索热词", "数值": "安全帽", "说明": "来自搜索导出和问题分类"},
        ]
    )
    for path in (
        "ledger.md", "impact.md", "fix.md", "review.md", "approval.md", "search.md", "governance.md",
        "health.md", "repair.md", "sla.md", "cold.md", "restore.md", "trend.md", "safety_preview.md",
        "safety_exec.md", "root.md", "capacity.md",
    ):
        (tmp_path / path).write_text("# 报告\n", encoding="utf-8")

    def fake_sync(**kwargs):
        calls["sync"] += 1
        return snapshot

    def fake_search(*args, **kwargs):
        calls["search"] += 1
        return [
            SimpleNamespace(
                result_id="result_001",
                module="告警工单",
                title="安全帽检测",
                summary="高风险告警",
                matched_text="命中安全帽检测",
                occurred_at="2026-04-23 15:59:00",
                status="待处理",
                reference_path=str(tmp_path / "fix.md"),
                target_page="ops_closed_loop",
            )
        ]

    def fake_export(*args, **kwargs):
        calls["export"] += 1
        return SimpleNamespace(result_count=1, markdown_path=str(tmp_path / "search.md"))

    def fake_save_template(*args, **kwargs):
        calls["template"] += 1
        return template

    def fake_apply_template(*args, **kwargs):
        calls["apply_template"] += 1
        template.use_count += 1
        return template, [
            SimpleNamespace(
                result_id="result_template",
                module="告警工单",
                title="安全帽检测",
                summary="模板命中",
                matched_text="模板命中安全帽检测",
                occurred_at="2026-04-23 16:05:00",
                status="待处理",
                reference_path=str(tmp_path / "fix.md"),
                target_page="ops_closed_loop",
            )
        ]

    def fake_impact(**kwargs):
        calls["impact"] += 1
        return impact

    def fake_fix(**kwargs):
        calls["fix"] += 1
        return fix_run

    def fake_create_approval(*args, **kwargs):
        calls["approval"] += 1
        return approval

    def fake_approve(*args, **kwargs):
        calls["approve"] += 1
        approval.status = "已执行并复盘"
        approval.execution_summary = "已记录执行后复盘。"
        return approval

    def fake_action(*args, **kwargs):
        calls["action"] += 1
        return SimpleNamespace(
            action_key="create_ticket",
            title="摄像头模型缺失",
            status="已执行",
            summary="已创建处置工单。",
            report_path="",
        )

    def fake_preview(*args, **kwargs):
        calls["preview"] += 1
        return SimpleNamespace(
            title="创建处置工单",
            summary="将影响 1 个对象。",
            requires_confirmation=False,
            impacted_items=[{"类型": "工单台账", "对象": "tickets.json", "影响": "追加工单"}],
            warnings=[],
            markdown_path=str(tmp_path / "preview.md"),
        )

    def fake_governance_report(**kwargs):
        calls["gov_report"] += 1
        return SimpleNamespace(markdown_path=str(tmp_path / "governance.md"))

    def fake_compress(**kwargs):
        calls["compress"] += 1
        return SimpleNamespace(summary="已归档 1 个冷数据文件。", archive_dir=str(tmp_path), archive_zip_path="", markdown_path=str(tmp_path / "compress.md"))

    def fake_review(**kwargs):
        calls["review"] += 1
        return review

    def fake_backup(*args, **kwargs):
        calls["backup"] += 1
        return SimpleNamespace(
            summary="已备份 1 条记录。",
            backup_zip_path=str(tmp_path / "backup.zip"),
            manifest_path=str(tmp_path / "manifest.json"),
        )

    def fake_inspection(*args, **kwargs):
        calls["inspection"] += 1
        return inspection

    def fake_save_inspection(*args, **kwargs):
        calls["save_inspection"] += 1
        return SimpleNamespace(enabled=True, interval_hours=24)

    def fake_health(**kwargs):
        calls["health"] += 1
        return health

    def fake_repair(**kwargs):
        calls["repair"] += 1
        return repair

    def fake_sla(**kwargs):
        calls["sla"] += 1
        return [sla]

    def fake_cold_preview(**kwargs):
        calls["cold_preview"] += 1
        return cold_preview

    def fake_cold_restore(**kwargs):
        calls["cold_restore"] += 1
        return cold_restore

    def fake_trend(**kwargs):
        calls["trend"] += 1
        return trend

    def fake_safety_preview(*args, **kwargs):
        calls["safety_preview"] += 1
        return safety_preview

    def fake_safety_exec(*args, **kwargs):
        calls["safety_exec"] += 1
        return safety_exec

    def fake_kb_refresh(**kwargs):
        calls["kb_refresh"] += 1
        return [article]

    def fake_kb_search(*args, **kwargs):
        calls["kb_search"] += 1
        return [article]

    def fake_root_cause(**kwargs):
        calls["root_cause"] += 1
        return root_cause

    def fake_save_sub(*args, **kwargs):
        calls["save_sub"] += 1
        return subscription

    def fake_dispatch(**kwargs):
        calls["dispatch"] += 1
        return [distribution]

    def fake_capacity(**kwargs):
        calls["capacity"] += 1
        return capacity

    def fake_assets(**kwargs):
        calls["assets"] += 1
        return [asset]

    monkeypatch.setattr(page_module, "list_ops_center_sqlite_ledger_snapshots", lambda **kwargs: [snapshot])
    monkeypatch.setattr(page_module, "build_ops_governance_dashboard_snapshot", lambda **kwargs: dashboard)
    monkeypatch.setattr(page_module, "get_ops_ledger_auto_sync_state", lambda **kwargs: SimpleNamespace(enabled=False, interval_minutes=5, last_status=""))
    monkeypatch.setattr(page_module, "set_ops_ledger_auto_sync_state", lambda **kwargs: SimpleNamespace(enabled=True, interval_minutes=5))
    monkeypatch.setattr(page_module, "get_ops_governance_inspection_schedule", lambda **kwargs: SimpleNamespace(enabled=True, interval_hours=24))
    monkeypatch.setattr(page_module, "save_ops_governance_inspection_schedule", fake_save_inspection)
    monkeypatch.setattr(page_module, "run_ops_ledger_incremental_sync", fake_sync)
    monkeypatch.setattr(page_module, "run_due_ops_ledger_auto_sync", lambda **kwargs: SimpleNamespace(last_status="定时同步完成"))
    monkeypatch.setattr(page_module, "run_due_ops_governance_inspection", lambda **kwargs: None)
    monkeypatch.setattr(page_module, "run_ops_governance_inspection_once", fake_inspection)
    monkeypatch.setattr(page_module, "list_ops_search_templates", lambda **kwargs: [template])
    monkeypatch.setattr(page_module, "list_ops_ledger_sync_metrics", lambda **kwargs: [metric])
    monkeypatch.setattr(page_module, "list_ops_ledger_slow_queries", lambda **kwargs: [slow_query])
    monkeypatch.setattr(page_module, "list_ops_governance_inspection_runs", lambda **kwargs: [inspection])
    monkeypatch.setattr(page_module, "list_ops_ledger_index_health_advices", lambda **kwargs: [health])
    monkeypatch.setattr(page_module, "list_ops_config_approval_sla_reminders", lambda **kwargs: [sla])
    monkeypatch.setattr(page_module, "list_ops_center_cold_restore_previews", lambda **kwargs: [cold_preview])
    monkeypatch.setattr(page_module, "list_ops_governance_trend_snapshots", lambda **kwargs: [trend])
    monkeypatch.setattr(page_module, "list_ops_governance_safety_executions", lambda **kwargs: [safety_exec])
    monkeypatch.setattr(page_module, "list_ops_knowledge_articles", lambda **kwargs: [article])
    monkeypatch.setattr(page_module, "list_ops_root_cause_graphs", lambda **kwargs: [root_cause])
    monkeypatch.setattr(page_module, "list_ops_report_distributions", lambda **kwargs: [distribution])
    monkeypatch.setattr(page_module, "list_ops_report_subscriptions", lambda **kwargs: [subscription])
    monkeypatch.setattr(page_module, "list_ops_capacity_forecasts", lambda **kwargs: [capacity])
    monkeypatch.setattr(page_module, "list_ops_asset_lifecycle_records", lambda **kwargs: [asset])
    monkeypatch.setattr(page_module, "list_ops_config_impact_reports", lambda **kwargs: [impact])
    monkeypatch.setattr(page_module, "list_ops_config_change_approvals", lambda **kwargs: [approval])
    monkeypatch.setattr(page_module, "list_ops_quick_fix_runs", lambda **kwargs: [fix_run])
    monkeypatch.setattr(page_module, "list_ops_quick_fix_actions", lambda **kwargs: [action])
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **kwargs: [review])
    monkeypatch.setattr(page_module, "sync_ops_center_sqlite_ledger", fake_sync)
    monkeypatch.setattr(page_module, "search_ops_center_ledger", fake_search)
    monkeypatch.setattr(page_module, "export_ops_center_search_results", fake_export)
    monkeypatch.setattr(page_module, "save_ops_search_template", fake_save_template)
    monkeypatch.setattr(page_module, "apply_ops_search_template", fake_apply_template)
    monkeypatch.setattr(page_module, "estimate_ops_config_change_impact", fake_impact)
    monkeypatch.setattr(page_module, "create_ops_config_change_approval_from_impact", fake_create_approval)
    monkeypatch.setattr(page_module, "approve_ops_config_change_approval", fake_approve)
    monkeypatch.setattr(page_module, "reject_ops_config_change_approval", lambda *args, **kwargs: approval)
    monkeypatch.setattr(page_module, "run_ops_quick_fix_center", fake_fix)
    monkeypatch.setattr(page_module, "preview_ops_quick_fix_action", fake_preview)
    monkeypatch.setattr(page_module, "execute_ops_quick_fix_action", fake_action)
    monkeypatch.setattr(page_module, "export_ops_governance_report", fake_governance_report)
    monkeypatch.setattr(page_module, "run_ops_center_monthly_compression", fake_compress)
    monkeypatch.setattr(page_module, "build_model_release_effect_review_v2", fake_review)
    monkeypatch.setattr(page_module, "backup_ops_ledger_module", fake_backup)
    monkeypatch.setattr(page_module, "analyze_ops_ledger_index_health", fake_health)
    monkeypatch.setattr(page_module, "repair_ops_ledger_index_health", fake_repair)
    monkeypatch.setattr(page_module, "generate_ops_config_approval_sla_reminders", fake_sla)
    monkeypatch.setattr(page_module, "preview_ops_center_cold_restore", fake_cold_preview)
    monkeypatch.setattr(page_module, "execute_ops_center_cold_restore", fake_cold_restore)
    monkeypatch.setattr(page_module, "build_ops_governance_trend_snapshot", fake_trend)
    monkeypatch.setattr(page_module, "preview_ops_governance_safety_action", fake_safety_preview)
    monkeypatch.setattr(page_module, "execute_ops_governance_safety_action", fake_safety_exec)
    monkeypatch.setattr(page_module, "refresh_ops_knowledge_base", fake_kb_refresh)
    monkeypatch.setattr(page_module, "search_ops_knowledge_base", fake_kb_search)
    monkeypatch.setattr(page_module, "build_ops_root_cause_graph", fake_root_cause)
    monkeypatch.setattr(page_module, "save_ops_report_subscription", fake_save_sub)
    monkeypatch.setattr(page_module, "dispatch_ops_report_subscriptions", fake_dispatch)
    monkeypatch.setattr(page_module, "generate_ops_capacity_forecast", fake_capacity)
    monkeypatch.setattr(page_module, "build_ops_asset_lifecycle_snapshot", fake_assets)

    page = page_module.OpsGovernanceCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "SQLite 台账" in page._ledger_lbl.text()
    assert page._metric_table.rowCount() == 1
    assert page._slow_query_table.rowCount() == 1
    assert page._inspection_table.rowCount() == 1
    assert page._health_table.rowCount() == 1
    assert page._sla_table.rowCount() == 1
    assert page._cold_table.rowCount() == 1
    assert page._trend_table.rowCount() == 1
    assert page._safety_table.rowCount() == 1
    assert page._knowledge_table.rowCount() == 1
    assert page._root_cause_table.rowCount() == 1
    assert page._distribution_table.rowCount() == 1
    assert page._capacity_table.rowCount() == 1
    assert page._asset_table.rowCount() == 1
    assert page._impact_table.rowCount() == 1
    assert page._approval_table.rowCount() == 1
    assert page._fix_table.rowCount() == 1
    assert page._action_table.rowCount() == 1
    assert page._review_table.rowCount() == 1

    page._sync_ledger()
    page._search_edit.setText("安全帽")
    page._run_search()
    assert page._search_table.rowCount() == 1
    page._export_search_results()
    page._save_search_template()
    page._template_combo.setCurrentIndex(1)
    page._apply_search_template()
    page._run_impact()
    assert "配置变更影响预估" in page._detail_text.toPlainText()
    page._impact_table.selectRow(0)
    page._create_approval_from_selected_impact()
    assert "配置变更审批预演闭环" in page._detail_text.toPlainText()
    page._approval_table.selectRow(0)
    page._approve_selected_change()
    assert "已记录执行后复盘" in page._detail_text.toPlainText()
    page._run_quick_fix()
    assert "快速修复" in page._detail_text.toPlainText()
    page._action_table.selectRow(0)
    page._preview_selected_fix_action()
    assert "快速修复动作执行前预览" in page._detail_text.toPlainText()
    page._execute_selected_fix_action()
    assert "现场问题一键修复动作留痕" in page._detail_text.toPlainText()
    page._export_governance_report()
    page._run_monthly_compression()
    page._save_governance_inspection_schedule()
    page._run_governance_inspection()
    assert "治理中心定时巡检" in page._detail_text.toPlainText()
    page._analyze_ledger_health()
    assert "SQLite 索引健康" in page._detail_text.toPlainText()
    page._repair_ledger_health()
    assert "SQLite 索引自修复" in page._detail_text.toPlainText()
    page._refresh_sla_reminders()
    assert "审批 SLA 提醒" in page._detail_text.toPlainText()
    page._preview_cold_restore()
    assert "冷数据恢复向导" in page._detail_text.toPlainText()
    page._execute_cold_restore()
    assert "冷数据恢复向导" in page._detail_text.toPlainText()
    page._build_governance_trend()
    assert "治理趋势图表" in page._detail_text.toPlainText()
    page._preview_safety_action()
    assert "治理自动执行安全阀预演" in page._detail_text.toPlainText()
    page._execute_safety_action()
    assert "治理自动执行安全阀留痕" in page._detail_text.toPlainText()
    page._refresh_knowledge_base()
    assert "运维知识库" in page._detail_text.toPlainText()
    page._search_knowledge_base()
    assert "修复方案查询完成" in page._detail_text.toPlainText()
    page._build_root_cause_graph()
    assert "异常根因关系图" in page._detail_text.toPlainText()
    page._save_report_subscription()
    assert "报告订阅已保存" in page._detail_text.toPlainText()
    page._dispatch_reports()
    assert "报告订阅分发完成" in page._detail_text.toPlainText()
    page._generate_capacity_forecast()
    assert "容量预测与保留策略推荐" in page._detail_text.toPlainText()
    page._refresh_asset_lifecycle()
    assert "现场资产生命周期台账" in page._detail_text.toPlainText()
    page._run_release_review()
    assert "模型上线效果自动复盘二期" in page._detail_text.toPlainText()
    page._backup_selected_module()

    assert calls == {
        "sync": 1,
        "search": 1,
        "export": 1,
        "template": 1,
        "apply_template": 1,
        "impact": 1,
        "approval": 1,
        "approve": 1,
        "fix": 1,
        "preview": 1,
        "action": 1,
        "gov_report": 1,
        "compress": 1,
        "review": 1,
        "backup": 1,
        "inspection": 1,
        "save_inspection": 1,
        "health": 1,
        "repair": 1,
        "sla": 1,
        "cold_preview": 1,
        "cold_restore": 1,
        "trend": 1,
        "safety_preview": 1,
        "safety_exec": 1,
        "kb_refresh": 1,
        "kb_search": 1,
        "root_cause": 1,
        "save_sub": 1,
        "dispatch": 1,
        "capacity": 1,
        "assets": 1,
    }


def test_ops_governance_center_registered_in_navigation(qtbot):
    page_ids = [item[0] for _, _, items in NavBar._SECTIONS for item in items]
    assert "ops_governance_hub" in page_ids
    assert "ops_governance_center" not in page_ids
    assert "ops_config_approval" not in page_ids

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_governance_hub" in manager._lazy_registry
    assert "ops_governance_center" not in manager._lazy_registry
    assert "ops_config_approval" not in manager._lazy_registry
    assert manager._resolve_page_alias("ops_governance_center") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_governance_center"},
    )
    assert manager._resolve_page_alias("ops_config_approval") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_config_approval"},
    )
