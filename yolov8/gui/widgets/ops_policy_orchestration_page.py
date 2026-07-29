#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运维自动策略编排页。"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

import re
from uuid import uuid4
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QTableWidgetItem, QWidget
from yolov8.gui.widgets.ops_policy_orchestration_flow import OpsPolicyFlowMixin
from yolov8.gui.widgets.ops_policy_orchestration_digest import OpsPolicyDigestMixin
from yolov8.gui.widgets.ops_policy_orchestration_reports import OpsPolicyReportMixin
from yolov8.gui.widgets.ops_policy_orchestration_sections import (
    install_ops_policy_orchestration_sections,
)
from yolov8.gui.widgets.ops_policy_orchestration_refresh import (
    install_ops_policy_orchestration_refresh,
)
from yolov8.gui.widgets.ops_policy_orchestration_details import (
    build_policy_detail_text,
    format_digest_delivery_scope,
    format_digest_message_types,
    format_digest_template,
    value as _value,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_policy_visual import (
    build_ops_policy_flow_snapshot,
    delete_ops_policy_flow_template,
    list_ops_policy_flow_templates,
    save_ops_policy_flow_template,
)
from yolov8.utils.ops_feature_hub import (
    approve_ops_policy_approval,
    build_ops_policy_effect_leaderboard,
    build_ops_policy_impact_analysis,
    build_ops_policy_trend_snapshot,
    create_ops_policy_approval_from_preview,
    generate_ops_policy_hit_digest_report,
    list_ops_policy_approvals,
    list_ops_policy_approval_previews,
    list_ops_policy_digest_delivery_templates,
    list_ops_policy_digest_schedules,
    list_ops_policy_digest_reports,
    list_ops_policy_impact_analyses,
    list_ops_policy_orchestration_runs,
    list_ops_policy_rollbacks,
    list_ops_policy_rules,
    list_ops_policy_schedules,
    list_ops_policy_simulations,
    preview_ops_policy_actions_for_approval,
    release_ops_policy_sync_pause,
    reject_ops_policy_approval,
    rollback_ops_policy_execution,
    run_due_ops_policy_digest_schedules,
    run_due_ops_policy_schedules,
    save_ops_policy_digest_delivery_template,
    save_ops_policy_digest_schedule,
    run_ops_policy_orchestration,
    save_ops_policy_schedule,
    simulate_ops_policy_orchestration,
    upsert_ops_policy_rule,
)



class OpsPolicyOrchestrationPage(OpsPolicyFlowMixin, OpsPolicyDigestMixin, OpsPolicyReportMixin, QWidget):
    """把收件箱、健康预测、批量失败和上线观察串成可配置自动策略。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._rules = []
        self._runs = []
        self._schedules = []
        self._digest_schedules = []
        self._digest_templates = []
        self._simulations = []
        self._rollbacks = []
        self._approval_previews = []
        self._approvals = []
        self._digests = []
        self._impact_analyses = []
        self._rule_leaderboard = []
        self._site_leaderboard = []
        self._trend = None
        self._impact = None
        self._flow_snapshot = None
        self._flow_templates = []
        self._current_flow_template_id = ""
        self._loading_flow_editor = False
        self._active_detail_source = "run"
        self._last_open_path = ""
        self._editing_rule_id = ""
        self._loading_editor = False
        self._build_ui()
        self._refresh_page()






    def _selected_rule(self):
        rows = sorted({item.row() for item in self._rule_table.selectedItems()})
        if not rows or rows[0] >= len(self._rules):
            return None
        return self._rules[rows[0]]

    def _selected_run(self):
        rows = sorted({item.row() for item in self._run_table.selectedItems()})
        if not rows or rows[0] >= len(self._runs):
            return None
        return self._runs[rows[0]]

    def _selected_schedule(self):
        rows = sorted({item.row() for item in self._schedule_table.selectedItems()})
        if not rows or rows[0] >= len(self._schedules):
            return None
        return self._schedules[rows[0]]

    def _selected_digest_schedule(self):
        rows = sorted({item.row() for item in self._digest_schedule_table.selectedItems()})
        if not rows or rows[0] >= len(self._digest_schedules):
            return None
        return self._digest_schedules[rows[0]]

    def _selected_simulation(self):
        rows = sorted({item.row() for item in self._simulation_table.selectedItems()})
        if not rows or rows[0] >= len(self._simulations):
            return None
        return self._simulations[rows[0]]

    def _selected_approval_preview(self):
        rows = sorted({item.row() for item in self._approval_preview_table.selectedItems()})
        if not rows or rows[0] >= len(self._approval_previews):
            return None
        return self._approval_previews[rows[0]]

    def _selected_approval(self):
        rows = sorted({item.row() for item in self._approval_table.selectedItems()})
        if not rows or rows[0] >= len(self._approvals):
            return None
        return self._approvals[rows[0]]

    def _selected_digest(self):
        rows = sorted({item.row() for item in self._digest_table.selectedItems()})
        if not rows or rows[0] >= len(self._digests):
            return None
        return self._digests[rows[0]]

    def _selected_rollback(self):
        rows = sorted({item.row() for item in self._rollback_table.selectedItems()})
        if not rows or rows[0] >= len(self._rollbacks):
            return None
        return self._rollbacks[rows[0]]

    def _selected_impact(self):
        rows = sorted({item.row() for item in self._impact_table.selectedItems()})
        if not rows or rows[0] >= len(self._impact_analyses):
            return None
        return self._impact_analyses[rows[0]]

    def _selected_rule_leaderboard(self):
        rows = sorted({item.row() for item in self._rule_leaderboard_table.selectedItems()})
        if not rows or rows[0] >= len(self._rule_leaderboard):
            return None
        return self._rule_leaderboard[rows[0]]

    def _selected_site_leaderboard(self):
        rows = sorted({item.row() for item in self._site_leaderboard_table.selectedItems()})
        if not rows or rows[0] >= len(self._site_leaderboard):
            return None
        return self._site_leaderboard[rows[0]]


















    def _split_editor_values(self, text: str) -> list[str]:
        return [item.strip() for item in re.split(r"[、,，;；\n]+", text or "") if item.strip()]

    def _load_rule_editor(self, rule) -> None:
        self._loading_editor = True
        try:
            self._editing_rule_id = str(_value(rule, "rule_id", "") or "")
            self._rule_name_edit.setText(str(_value(rule, "name", "高风险站点自动编排")))
            self._rule_desc_edit.setText(str(_value(rule, "description", "")))
            self._rule_enabled_check.setChecked(bool(_value(rule, "enabled", True)))
            self._min_signal_spin.setValue(max(int(_value(rule, "min_signal_count", 2) or 2), 1))
            self._health_chain_spin.setValue(max(int(_value(rule, "health_consecutive", 2) or 2), 1))
            self._batch_failed_spin.setValue(max(int(_value(rule, "batch_failed_threshold", 1) or 1), 1))
            self._cooldown_spin.setValue(max(int(_value(rule, "cooldown_minutes", 60) or 60), 1))
            self._sources_edit.setText("、".join(list(_value(rule, "signal_sources", []) or ["收件箱", "健康预测", "批量任务失败", "上线观察"])))
            self._actions_edit.setText("、".join(list(_value(rule, "actions", []) or ["生成巡检任务", "暂停站点同步", "催办收件箱", "生成处置工单", "记录周报备注"])))
            self._keywords_edit.setText("、".join(list(_value(rule, "observation_keywords", []) or ["建议回滚", "建议降级", "高风险", "回滚", "告警上升"])))
            self._note_edit.setText(str(_value(rule, "note", "")))
        finally:
            self._loading_editor = False

    def _build_rule_payload(self, *, save_as_new: bool) -> dict:
        name = self._rule_name_edit.text().strip() or "未命名策略"
        rule_id = "" if save_as_new else self._editing_rule_id
        if not rule_id:
            rule_id = f"ops_policy_gui_{uuid4().hex[:10]}"
        return {
            "rule_id": rule_id,
            "name": name,
            "description": self._rule_desc_edit.text().strip(),
            "enabled": self._rule_enabled_check.isChecked(),
            "min_signal_count": self._min_signal_spin.value(),
            "signal_sources": self._split_editor_values(self._sources_edit.text()),
            "min_priority": 2,
            "health_consecutive": self._health_chain_spin.value(),
            "batch_failed_threshold": self._batch_failed_spin.value(),
            "observation_keywords": self._split_editor_values(self._keywords_edit.text()),
            "actions": self._split_editor_values(self._actions_edit.text()),
            "cooldown_minutes": self._cooldown_spin.value(),
            "note": self._note_edit.text().strip(),
        }

    def _save_rule(self, *, save_as_new: bool) -> None:
        payload = self._build_rule_payload(save_as_new=save_as_new)
        saved = upsert_ops_policy_rule(payload, project_root=self._project_root)
        self._editing_rule_id = saved.rule_id
        self._refresh_page()
        for row in range(self._rule_table.rowCount()):
            item = self._rule_table.item(row, 0)
            if item and item.data(Qt.ItemDataRole.UserRole) == saved.rule_id:
                self._rule_table.selectRow(row)
                break
        ToastNotification.show_message(f"策略已保存：{saved.name}", level="OK")
        self._status_lbl.setText(f"策略已保存：{saved.name}")

    def _save_current_rule(self) -> None:
        self._save_rule(save_as_new=False)

    def _save_as_new_rule(self) -> None:
        self._save_rule(save_as_new=True)

    def _reload_selected_rule(self) -> None:
        self._load_rule_editor(self._selected_rule())
        ToastNotification.show_message("已从选中策略重新载入配置。", level="OK")

    def _selected_rule_ids(self) -> list[str]:
        rule = self._selected_rule()
        rule_id = str(_value(rule, "rule_id", "") or "")
        return [rule_id] if rule_id else []

    def _save_schedule(self) -> None:
        schedule = save_ops_policy_schedule(
            project_root=self._project_root,
            enabled=self._schedule_enabled_check.isChecked(),
            interval_minutes=self._schedule_interval_spin.value(),
            rule_ids=self._selected_rule_ids(),
            dry_run=self._schedule_dry_run_check.isChecked(),
            max_retries=self._schedule_max_retries_spin.value(),
            backoff_minutes=self._schedule_backoff_spin.value(),
            note="GUI 保存的策略编排自动运行排程",
        )
        self._refresh_page()
        ToastNotification.show_message(f"自动运行排程已保存：{schedule.interval_minutes} 分钟一次。", level="OK")

    def _run_due_schedules(self) -> None:
        records = run_due_ops_policy_schedules(project_root=self._project_root)
        self._refresh_page()
        if records:
            self._active_detail_source = "schedule"
            self._schedule_table.selectRow(0)
            self._refresh_detail()
        failed = sum(1 for item in records if "失败" in str(_value(item, "last_status", "")))
        ToastNotification.show_message(f"到期排程执行完成：{len(records)} 条，失败 {failed} 条。", level="WARN" if failed else "OK")

    def _simulate_orchestration(self) -> None:
        records = simulate_ops_policy_orchestration(
            project_root=self._project_root,
            rule_ids=self._selected_rule_ids(),
            persist=True,
        )
        self._refresh_page()
        if records:
            self._active_detail_source = "simulation"
            self._simulation_table.selectRow(0)
            self._refresh_detail()
        triggered = sum(1 for item in records if bool(_value(item, "would_trigger", False)))
        ToastNotification.show_message(f"策略命中模拟完成：预计触发 {triggered} 条。", level="OK")

    def _preview_for_approval(self) -> None:
        records = preview_ops_policy_actions_for_approval(
            project_root=self._project_root,
            rule_ids=self._selected_rule_ids(),
        )
        if records:
            self._last_open_path = str(_value(records[0], "markdown_path", "") or self._last_open_path)
        self._refresh_page()
        if records:
            self._active_detail_source = "approval_preview"
            self._approval_preview_table.selectRow(0)
            self._refresh_detail()
        approval_count = sum(1 for item in records if bool(_value(item, "approval_required", False)))
        ToastNotification.show_message(f"审批前预演完成：建议审批 {approval_count} 条。", level="OK")

    def _create_approval_from_preview(self) -> None:
        preview = self._selected_approval_preview()
        preview_id = str(_value(preview, "preview_id", "") or "")
        if not preview_id:
            ToastNotification.show_message("请先选择一条审批前预演记录。", level="WARN")
            return
        record = create_ops_policy_approval_from_preview(
            preview_id,
            project_root=self._project_root,
            operator="GUI",
            note=self._approval_note_edit.text().strip(),
            conclusion=self._approval_conclusion_edit.text().strip(),
        )
        self._last_open_path = str(_value(record, "report_path", "") or self._last_open_path)
        self._refresh_page()
        if self._approval_table.rowCount():
            self._active_detail_source = "approval"
            self._approval_table.selectRow(0)
            self._refresh_detail()
        ToastNotification.show_message(f"策略审批单已创建：{record.rule_name}", level="OK")

    def _approve_selected_approval(self) -> None:
        approval = self._selected_approval()
        approval_id = str(_value(approval, "approval_id", "") or "")
        if not approval_id:
            ToastNotification.show_message("请先选择一条策略审批单。", level="WARN")
            return
        try:
            record = approve_ops_policy_approval(
                approval_id,
                project_root=self._project_root,
                operator="GUI",
                note=self._approval_note_edit.text().strip(),
                conclusion=self._approval_conclusion_edit.text().strip(),
            )
        except Exception as exc:
            ToastNotification.show_message(f"审批执行失败：{exc}", level="WARN")
            return
        self._last_open_path = str(_value(record, "report_path", "") or self._last_open_path)
        self._refresh_page()
        if self._approval_table.rowCount():
            self._active_detail_source = "approval"
            self._approval_table.selectRow(0)
            self._refresh_detail()
        ToastNotification.show_message(f"策略审批已完成：{record.status}", level="OK")

    def _reject_selected_approval(self) -> None:
        approval = self._selected_approval()
        approval_id = str(_value(approval, "approval_id", "") or "")
        if not approval_id:
            ToastNotification.show_message("请先选择一条策略审批单。", level="WARN")
            return
        try:
            record = reject_ops_policy_approval(
                approval_id,
                project_root=self._project_root,
                operator="GUI",
                reason=self._approval_conclusion_edit.text().strip() or self._approval_note_edit.text().strip(),
            )
        except Exception as exc:
            ToastNotification.show_message(f"驳回审批失败：{exc}", level="WARN")
            return
        self._last_open_path = str(_value(record, "report_path", "") or self._last_open_path)
        self._refresh_page()
        if self._approval_table.rowCount():
            self._active_detail_source = "approval"
            self._approval_table.selectRow(0)
            self._refresh_detail()
        ToastNotification.show_message("策略审批单已驳回。", level="OK")

    def _refresh_impact_analysis(self) -> None:
        record = build_ops_policy_impact_analysis(project_root=self._project_root, days=30, persist=True)
        self._last_open_path = str(_value(record, "markdown_path", "") or self._last_open_path)
        self._refresh_page()
        self._active_detail_source = "impact"
        self._impact_table.selectRow(0)
        self._refresh_detail()
        ToastNotification.show_message(
            f"策略影响分析已生成：估算节省 {_value(record, 'estimated_manual_minutes_saved', 0)} 分钟。",
            level="OK",
        )

    def _release_selected_site_pause(self) -> None:
        record = self._selected_run()
        site_id = str(_value(record, "site_id", "") or "")
        rollback = release_ops_policy_sync_pause(
            project_root=self._project_root,
            site_id=site_id,
            note="GUI 一键解除暂停同步",
        )
        self._refresh_page()
        self._active_detail_source = "rollback"
        if self._rollback_table.rowCount():
            self._rollback_table.selectRow(0)
        self._refresh_detail()
        ToastNotification.show_message(rollback.summary, level="OK" if rollback.affected_site_ids else "WARN")

    def _rollback_selected_execution(self) -> None:
        record = self._selected_run()
        execution_id = str(_value(record, "execution_id", "") or "")
        if not execution_id:
            ToastNotification.show_message("请先选择一条可回滚的策略执行记录。", level="WARN")
            return
        rollback = rollback_ops_policy_execution(
            execution_id,
            project_root=self._project_root,
            note="GUI 执行的策略动作回滚",
        )
        self._refresh_page()
        self._active_detail_source = "rollback"
        if self._rollback_table.rowCount():
            self._rollback_table.selectRow(0)
        self._refresh_detail()
        ToastNotification.show_message(rollback.summary, level="OK")

    def _execute(self, *, dry_run: bool) -> None:
        records = run_ops_policy_orchestration(project_root=self._project_root, dry_run=dry_run)
        if records:
            self._last_open_path = records[0].markdown_path
        self._refresh_page()
        if records:
            self._active_detail_source = "run"
            self._run_table.selectRow(0)
            self._refresh_detail()
        label = "预演" if dry_run else "执行"
        ToastNotification.show_message(f"策略编排{label}完成：命中 {len(records)} 条。", level="OK")
        self._status_lbl.setText(f"策略编排{label}完成：命中 {len(records)} 条。")

    def _run_orchestration(self) -> None:
        self._execute(dry_run=False)

    def _dry_run_orchestration(self) -> None:
        self._execute(dry_run=True)


install_ops_policy_orchestration_sections(OpsPolicyOrchestrationPage)
install_ops_policy_orchestration_refresh(OpsPolicyOrchestrationPage)

__all__ = ["OpsPolicyOrchestrationPage"]
