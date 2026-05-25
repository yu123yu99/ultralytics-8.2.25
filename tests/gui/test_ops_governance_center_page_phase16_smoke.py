from types import SimpleNamespace

from yolov8.gui.widgets import ops_governance_center_page as page_module


def test_ops_governance_center_phase16_widgets_and_actions(qtbot, monkeypatch, tmp_path):
    calls = {
        "learn": 0,
        "save_investigation": 0,
        "review_investigation": 0,
        "refresh_receipt": 0,
        "mark_read": 0,
        "signoff": 0,
        "remind": 0,
        "capacity_followup": 0,
        "asset_diff": 0,
    }

    dashboard = SimpleNamespace(
        cards=[
            {"标题": "SQLite 记录数", "数值": 8, "说明": "测试数据"},
            {"标题": "待办问题", "数值": 1, "说明": "测试"},
            {"标题": "高风险变更", "数值": 0, "说明": "测试"},
            {"标题": "最近复盘", "数值": "稳定", "说明": "测试"},
            {"标题": "搜索热词", "数值": "治理", "说明": "测试"},
        ]
    )
    snapshot = SimpleNamespace(
        record_count=8,
        indexed_modules=4,
        generated_at="2026-04-24 09:00:00",
        db_path=str(tmp_path / "ops.sqlite3"),
        markdown_path=str(tmp_path / "ledger.md"),
    )
    root_cause = SimpleNamespace(
        graph_id="graph_001",
        generated_at="2026-04-24 09:10:00",
        risk_level="中",
        nodes=[{"id": "n1"}],
        edges=[{"from": "n1", "to": "n2"}],
        summary="根因图已生成",
        suggestions=["先排查发布后的变化"],
        markdown_path=str(tmp_path / "root.md"),
    )
    state = {
        "investigation": SimpleNamespace(
            investigation_id="investigation_001",
            created_at="2026-04-24 09:11:00",
            updated_at="2026-04-24 09:11:00",
            title="发布后告警上升调查",
            graph_id="graph_001",
            keyword="告警上升",
            conclusion="",
            note="先保存",
            status="待复盘",
            markdown_path=str(tmp_path / "investigation.md"),
        ),
        "receipt": SimpleNamespace(
            receipt_id="receipt_001",
            report_type="治理日报",
            report_id="report_001",
            generated_at="2026-04-24 09:12:00",
            summary="治理日报待签收",
            report_path=str(tmp_path / "receipt.md"),
            source_module="ops_governance",
            signoff_status="待签收",
            signed_by="",
            signed_at="",
            read_count=0,
            last_read_at="",
            reminder_count=0,
            last_reminded_at="",
            note="",
        ),
        "followup": SimpleNamespace(
            followup_id="followup_001",
            created_at="2026-04-24 09:13:00",
            forecast_id="forecast_001",
            action_type="archive_ops_center",
            title="推荐执行归档压缩",
            severity="高",
            status="待处理",
            summary="热层增长较快",
            target_page="ops_governance_center",
            reference_path=str(tmp_path / "capacity.md"),
            suggestion="先执行长周期归档",
        ),
        "asset_diff": SimpleNamespace(
            diff_id="diff_001",
            generated_at="2026-04-24 09:14:00",
            current_snapshot_id="snapshot_002",
            previous_snapshot_id="snapshot_001",
            added_count=1,
            changed_count=1,
            removed_count=0,
            added_items=[{"asset_type": "模型", "asset_name": "best.pt"}],
            changed_items=[{"asset_type": "摄像头", "asset_name": "一号摄像头", "before_status": "启用", "after_status": "停用"}],
            removed_items=[],
            summary="资产变更已识别",
            markdown_path=str(tmp_path / "asset_diff.md"),
        ),
    }

    for file_name in ("ledger.md", "root.md", "investigation.md", "receipt.md", "capacity.md", "asset_diff.md"):
        (tmp_path / file_name).write_text("# smoke\n", encoding="utf-8")

    monkeypatch.setattr(page_module, "build_ops_governance_dashboard_snapshot", lambda **_kwargs: dashboard)
    monkeypatch.setattr(page_module, "get_ops_ledger_auto_sync_state", lambda **_kwargs: SimpleNamespace(enabled=False, interval_minutes=5, last_status=""))
    monkeypatch.setattr(page_module, "get_ops_governance_inspection_schedule", lambda **_kwargs: SimpleNamespace(enabled=True, interval_hours=24))
    monkeypatch.setattr(page_module, "list_ops_center_sqlite_ledger_snapshots", lambda **_kwargs: [snapshot])
    monkeypatch.setattr(page_module, "list_ops_search_templates", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_ledger_sync_metrics", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_ledger_slow_queries", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_governance_inspection_runs", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_ledger_index_health_advices", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_config_approval_sla_reminders", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_center_cold_restore_previews", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_governance_trend_snapshots", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_governance_safety_executions", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_knowledge_articles", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_root_cause_graphs", lambda **_kwargs: [root_cause])
    monkeypatch.setattr(page_module, "list_ops_root_cause_investigations", lambda **_kwargs: [state["investigation"]])
    monkeypatch.setattr(page_module, "list_ops_report_distributions", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "sync_ops_report_receipts", lambda **_kwargs: [state["receipt"]])
    monkeypatch.setattr(page_module, "list_ops_capacity_forecasts", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_capacity_followups", lambda **_kwargs: [state["followup"]])
    monkeypatch.setattr(page_module, "list_ops_asset_lifecycle_records", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_asset_lifecycle_snapshots", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_asset_lifecycle_diffs", lambda **_kwargs: [state["asset_diff"]])
    monkeypatch.setattr(page_module, "list_ops_config_impact_reports", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_config_change_approvals", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_quick_fix_runs", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_quick_fix_actions", lambda **_kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **_kwargs: [])

    monkeypatch.setattr(
        page_module,
        "run_ops_knowledge_auto_learning",
        lambda **_kwargs: calls.__setitem__("learn", calls["learn"] + 1) or SimpleNamespace(
            article_count=2,
            summary="自动学习完成",
            top_titles=["模型路径缺失", "慢查询排查"],
            markdown_path=str(tmp_path / "learn.md"),
        ),
    )

    def fake_save_investigation(*_args, **_kwargs):
        calls["save_investigation"] += 1
        state["investigation"] = SimpleNamespace(**{**state["investigation"].__dict__, "status": "待复盘"})
        return state["investigation"]

    def fake_review_investigation(*_args, **_kwargs):
        calls["review_investigation"] += 1
        state["investigation"] = SimpleNamespace(**{**state["investigation"].__dict__, "status": "已复盘", "conclusion": "已确认原因"})
        return state["investigation"]

    def fake_mark_read(*_args, **_kwargs):
        calls["mark_read"] += 1
        state["receipt"] = SimpleNamespace(**{**state["receipt"].__dict__, "read_count": 1, "last_read_at": "2026-04-24 09:20:00"})
        return state["receipt"]

    def fake_signoff(*_args, **_kwargs):
        calls["signoff"] += 1
        state["receipt"] = SimpleNamespace(**{**state["receipt"].__dict__, "signoff_status": "已签收", "signed_by": "现场负责人", "signed_at": "2026-04-24 09:21:00"})
        return state["receipt"]

    def fake_remind(*_args, **_kwargs):
        calls["remind"] += 1
        state["receipt"] = SimpleNamespace(**{**state["receipt"].__dict__, "reminder_count": 1, "last_reminded_at": "2026-04-24 09:22:00"})
        return state["receipt"]

    def fake_capacity_followup(*_args, **_kwargs):
        calls["capacity_followup"] += 1
        return [state["followup"]]

    def fake_asset_diff(*_args, **_kwargs):
        calls["asset_diff"] += 1
        return state["asset_diff"]

    monkeypatch.setattr(page_module, "save_ops_root_cause_investigation", fake_save_investigation)
    monkeypatch.setattr(page_module, "review_ops_root_cause_investigation", fake_review_investigation)
    monkeypatch.setattr(page_module, "mark_ops_report_receipt_read", fake_mark_read)
    monkeypatch.setattr(page_module, "signoff_ops_report_receipt", fake_signoff)
    monkeypatch.setattr(page_module, "remind_ops_report_receipt", fake_remind)
    monkeypatch.setattr(page_module, "run_ops_capacity_followups", fake_capacity_followup)
    monkeypatch.setattr(page_module, "compare_ops_asset_lifecycle_snapshots", fake_asset_diff)

    page = page_module.OpsGovernanceCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._investigation_table.rowCount() == 1
    assert page._receipt_table.rowCount() == 1
    assert page._capacity_followup_table.rowCount() == 1
    assert page._asset_diff_table.rowCount() == 1

    page._run_knowledge_auto_learning()
    assert "知识库自动学习" in page._detail_text.toPlainText()

    page._root_cause_table.selectRow(0)
    page._investigation_title_edit.setText("发布后告警上升调查")
    page._investigation_note_edit.setText("先保存")
    page._save_investigation_session()
    assert "根因图调查会话中心" in page._detail_text.toPlainText()

    page._investigation_table.selectRow(0)
    page._investigation_note_edit.setText("已确认原因")
    page._review_investigation_session()
    assert "已复盘" in page._detail_text.toPlainText()

    page._receipt_table.selectRow(0)
    page._mark_receipt_read()
    assert "已读次数：1" in page._detail_text.toPlainText()
    page._receipt_signer_edit.setText("现场负责人")
    page._signoff_receipt()
    assert "已签收" in page._detail_text.toPlainText()
    page._remind_receipt()
    assert "催办次数：1" in page._detail_text.toPlainText()

    page._run_capacity_followups()
    assert "容量预测自动联动" in page._detail_text.toPlainText()

    page._compare_asset_snapshots()
    assert "资产生命周期差异对比" in page._detail_text.toPlainText()

    assert calls == {
        "learn": 1,
        "save_investigation": 1,
        "review_investigation": 1,
        "refresh_receipt": 0,
        "mark_read": 1,
        "signoff": 1,
        "remind": 1,
        "capacity_followup": 1,
        "asset_diff": 1,
    }
