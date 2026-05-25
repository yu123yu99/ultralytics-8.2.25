from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView

from yolov8.gui.widgets import ops_policy_orchestration_page as page_module


def _rule() -> SimpleNamespace:
    return SimpleNamespace(
        rule_id="ops_policy_rule_001",
        name="高风险站点自动编排",
        enabled=True,
        min_signal_count=2,
        health_consecutive=2,
        batch_failed_threshold=1,
        cooldown_minutes=30,
        actions=["生成巡检任务", "暂停站点同步"],
        signal_sources=["消息中心", "健康预测"],
        description="用于策略流程编辑器二期 smoke。",
    )


def _snapshot(template_id: str = "") -> SimpleNamespace:
    approval_enabled = template_id != "tpl_night_disabled"
    return SimpleNamespace(
        summary="当前流程可执行，建议先审批后执行。",
        nodes=[
            SimpleNamespace(
                stage="信号采集",
                node_id="signals",
                title="消息中心/健康预测",
                status="已命中 2 类信号",
                description="聚合高优先级信号",
                enabled=True,
            ),
            SimpleNamespace(
                stage="动作编排",
                node_id="actions",
                title="巡检/工单/暂停同步",
                status="可执行 2 个动作",
                description="触发巡检并暂停同步",
                enabled=True,
            ),
            SimpleNamespace(
                stage="审批联动",
                node_id="approval",
                title="审批单",
                status="待审批" if approval_enabled else "已停用",
                description="高影响动作需审批",
                enabled=approval_enabled,
            ),
        ],
        suggestions=["建议先生成审批单，再执行高影响动作。"],
    )


def test_ops_policy_orchestration_page_phase2_can_manage_flow_templates(qtbot, monkeypatch, tmp_path):
    state = {"templates": [], "saved_payloads": []}
    notifications = []

    def _list_templates(**kwargs):
        rule_id = str(kwargs.get("rule_id", "") or "")
        rows = [item for item in state["templates"] if not rule_id or str(item.rule_id) == rule_id]
        limit = kwargs.get("limit")
        return rows[:limit] if limit else rows

    def _save_template(**kwargs):
        state["saved_payloads"].append(kwargs)
        record = SimpleNamespace(
            template_id="tpl_night_disabled",
            created_at="2026-04-25 18:00:00",
            updated_at="2026-04-25 18:00:00",
            name=kwargs.get("name", "夜班模板"),
            rule_id=kwargs.get("rule_id", ""),
            rule_name=kwargs.get("rule_name", ""),
            note=kwargs.get("note", ""),
            node_states=list(kwargs.get("node_states", []) or []),
            markdown_path=str(tmp_path / "flow_template.md"),
            json_path=str(tmp_path / "flow_template.json"),
        )
        state["templates"] = [record]
        return record

    def _delete_template(template_id, **kwargs):
        before = len(state["templates"])
        state["templates"] = [item for item in state["templates"] if item.template_id != template_id]
        return len(state["templates"]) != before

    monkeypatch.setattr(page_module, "list_ops_policy_rules", lambda **kwargs: [_rule()])
    monkeypatch.setattr(page_module, "list_ops_policy_orchestration_runs", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_schedules", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_digest_delivery_templates", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_digest_schedules", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_simulations", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_rollbacks", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_approval_previews", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_approvals", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_digest_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_policy_impact_analyses", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_ops_policy_effect_leaderboard", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "build_ops_policy_trend_snapshot",
        lambda **kwargs: SimpleNamespace(active_paused_site_count=0, schedule_count=0, daily_rows=[]),
    )
    monkeypatch.setattr(page_module, "build_ops_policy_flow_snapshot", lambda **kwargs: _snapshot(kwargs.get("template_id", "")))
    monkeypatch.setattr(page_module, "list_ops_policy_flow_templates", _list_templates)
    monkeypatch.setattr(page_module, "save_ops_policy_flow_template", _save_template)
    monkeypatch.setattr(page_module, "delete_ops_policy_flow_template", _delete_template)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.OpsPolicyOrchestrationPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._rule_table.selectRow(0)
    assert page._flow_table.columnCount() == 5
    assert page._flow_table.dragDropMode() == QAbstractItemView.DragDropMode.InternalMove
    assert "可执行" in page._flow_summary_lbl.text()

    page._flow_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    page._flow_template_name_edit.setText("夜班模板")
    page._save_flow_template()

    assert state["saved_payloads"]
    saved_nodes = list(state["saved_payloads"][-1]["node_states"])
    assert saved_nodes[0]["node_id"] == "signals"
    assert saved_nodes[0]["enabled"] is False
    assert page._flow_template_combo.count() == 2
    assert page._flow_template_combo.currentData() == "tpl_night_disabled"

    page._delete_flow_template()

    assert page._flow_template_combo.count() == 1
    assert notifications[-2] == ("已保存流程模板：夜班模板", "OK")
    assert notifications[-1] == ("流程模板已删除", "OK")
