#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运维治理中心页面。"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ops_governance_center_details import (
    value as _value,
    format_inspection_detail,
    format_health_detail,
    format_cold_preview_detail,
    format_trend_detail,
    format_safety_preview_detail,
    format_safety_execution_detail,
    format_knowledge_detail,
    format_root_cause_detail,
    format_capacity_detail,
    format_asset_detail,
    format_investigation_detail,
    format_receipt_detail,
    format_capacity_followup_detail,
    format_asset_diff_detail,
    format_impact_detail,
    format_approval_detail,
    format_fix_run_detail,
    format_action_record_detail,
    format_review_detail,
)
from yolov8.gui.widgets.ops_governance_center_actions import OpsGovernanceActionMixin
from yolov8.gui.widgets.ops_governance_center_fillers import OpsGovernanceFillMixin
from yolov8.gui.widgets.ops_governance_center_detail_mixins import OpsGovernanceDetailMixin
from yolov8.gui.widgets.ops_governance_center_tables import (
    selected_by_table,
)
from yolov8.gui.widgets.ops_governance_center_sections import (
    install_ops_governance_center_sections,
)
from yolov8.utils.ops_feature_hub import (
    analyze_ops_ledger_index_health,
    approve_ops_config_change_approval,
    backup_ops_ledger_module,
    build_model_release_effect_review_v2,
    build_ops_governance_dashboard_snapshot,
    build_ops_governance_trend_snapshot,
    build_ops_asset_lifecycle_snapshot,
    build_ops_root_cause_graph,
    create_ops_config_change_approval_from_impact,
    apply_ops_search_template,
    dispatch_ops_report_subscriptions,
    estimate_ops_config_change_impact,
    execute_ops_governance_safety_action,
    execute_ops_center_cold_restore,
    execute_ops_quick_fix_action,
    export_ops_governance_report,
    export_ops_center_search_results,
    generate_ops_config_approval_sla_reminders,
    generate_ops_capacity_forecast,
    get_ops_governance_inspection_schedule,
    get_ops_ledger_auto_sync_state,
    list_ops_asset_lifecycle_diffs,
    list_ops_asset_lifecycle_records,
    list_ops_asset_lifecycle_snapshots,
    list_ops_capacity_forecasts,
    list_ops_capacity_followups,
    list_ops_center_cold_restore_previews,
    list_ops_ledger_slow_queries,
    list_ops_ledger_index_health_advices,
    list_ops_ledger_sync_metrics,
    list_model_release_effect_review_v2_reports,
    list_ops_config_approval_sla_reminders,
    list_ops_config_change_approvals,
    list_ops_center_sqlite_ledger_snapshots,
    list_ops_config_impact_reports,
    list_ops_governance_inspection_runs,
    list_ops_governance_safety_executions,
    list_ops_knowledge_articles,
    list_ops_report_receipts,
    list_ops_report_distributions,
    list_ops_report_subscriptions,
    list_ops_root_cause_investigations,
    list_ops_root_cause_graphs,
    list_ops_governance_trend_snapshots,
    list_ops_quick_fix_actions,
    list_ops_quick_fix_runs,
    list_ops_search_templates,
    preview_ops_center_cold_restore,
    preview_ops_governance_safety_action,
    preview_ops_quick_fix_action,
    reject_ops_config_change_approval,
    repair_ops_ledger_index_health,
    restore_ops_ledger_module_backup,
    run_ops_center_monthly_compression,
    run_due_ops_ledger_auto_sync,
    run_due_ops_governance_inspection,
    run_ops_governance_inspection_once,
    run_ops_knowledge_auto_learning,
    run_ops_ledger_incremental_sync,
    run_ops_capacity_followups,
    run_ops_quick_fix_center,
    compare_ops_asset_lifecycle_snapshots,
    mark_ops_report_receipt_read,
    remind_ops_report_receipt,
    save_ops_report_subscription,
    save_ops_governance_inspection_schedule,
    save_ops_root_cause_investigation,
    save_ops_search_template,
    refresh_ops_knowledge_base,
    review_ops_root_cause_investigation,
    search_ops_knowledge_base,
    search_ops_center_ledger,
    signoff_ops_report_receipt,
    set_ops_ledger_auto_sync_state,
    sync_ops_center_sqlite_ledger,
    sync_ops_report_receipts,
)


LOGGER = logging.getLogger(__name__)



class OpsGovernanceCenterPage(OpsGovernanceActionMixin, OpsGovernanceFillMixin, OpsGovernanceDetailMixin, QWidget):
    """统一承载 SQLite 台账、全局搜索、影响预估、快速修复和上线复盘二期。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._last_open_path = ""
        self._search_results = []
        self._search_templates = []
        self._sync_metrics = []
        self._slow_queries = []
        self._inspection_runs = []
        self._ledger_health_advices = []
        self._sla_reminders = []
        self._cold_restore_previews = []
        self._trend_snapshots = []
        self._safety_executions = []
        self._knowledge_articles = []
        self._root_cause_graphs = []
        self._investigation_records = []
        self._report_distributions = []
        self._report_receipts = []
        self._capacity_forecasts = []
        self._capacity_followups = []
        self._asset_records = []
        self._asset_snapshots = []
        self._asset_diffs = []
        self._impact_reports = []
        self._approval_records = []
        self._quick_fix_runs = []
        self._quick_fix_actions = []
        self._release_reviews = []
        self._dashboard_labels = {}
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(60_000)
        self._auto_timer.timeout.connect(self._run_due_auto_sync)
        self._build_ui()
        self._run_startup_auto_sync()
        self._auto_timer.start()
        self._refresh_page()


    def _record_recoverable_refresh_error(self, area: str, exc: Exception) -> None:
        LOGGER.warning("运维治理中心刷新失败：%s", area, exc_info=exc)
        self._status_lbl.setText(f"{area}加载失败：{exc}")

    def _refresh_page(self) -> None:
        try:
            dashboard = build_ops_governance_dashboard_snapshot(project_root=self._project_root)
            self._fill_dashboard(dashboard)
        except Exception as exc:
            self._record_recoverable_refresh_error("治理概览", exc)
        try:
            state = get_ops_ledger_auto_sync_state(project_root=self._project_root)
            self._auto_sync_check.setChecked(bool(_value(state, "enabled", True)))
            self._auto_sync_minutes.setValue(int(_value(state, "interval_minutes", 5) or 5))
            if _value(state, "last_status"):
                self._status_lbl.setText(_value(state, "last_status"))
        except Exception as exc:
            self._record_recoverable_refresh_error("自动同步策略", exc)
        try:
            inspection_state = get_ops_governance_inspection_schedule(project_root=self._project_root)
            self._inspection_check.setChecked(bool(_value(inspection_state, "enabled", True)))
            self._inspection_hours.setValue(int(_value(inspection_state, "interval_hours", 24) or 24))
        except Exception as exc:
            self._record_recoverable_refresh_error("治理巡检计划", exc)
        snapshots = list_ops_center_sqlite_ledger_snapshots(project_root=self._project_root, limit=1)
        if snapshots:
            item = snapshots[0]
            self._ledger_lbl.setText(f"SQLite 台账：{item.record_count} 条记录，{item.indexed_modules} 个模块，最近同步 {item.generated_at}")
        self._search_templates = list_ops_search_templates(project_root=self._project_root, enabled_only=True, limit=50)
        self._sync_metrics = list_ops_ledger_sync_metrics(project_root=self._project_root, limit=30)
        self._slow_queries = list_ops_ledger_slow_queries(project_root=self._project_root, limit=30)
        self._inspection_runs = list_ops_governance_inspection_runs(project_root=self._project_root, limit=20)
        self._ledger_health_advices = list_ops_ledger_index_health_advices(project_root=self._project_root, limit=20)
        self._sla_reminders = list_ops_config_approval_sla_reminders(project_root=self._project_root, limit=20)
        self._cold_restore_previews = list_ops_center_cold_restore_previews(project_root=self._project_root, limit=20)
        self._trend_snapshots = list_ops_governance_trend_snapshots(project_root=self._project_root, limit=5)
        self._safety_executions = list_ops_governance_safety_executions(project_root=self._project_root, limit=20)
        self._knowledge_articles = list_ops_knowledge_articles(project_root=self._project_root, limit=20)
        self._root_cause_graphs = list_ops_root_cause_graphs(project_root=self._project_root, limit=20)
        self._investigation_records = list_ops_root_cause_investigations(project_root=self._project_root, limit=20)
        self._report_distributions = list_ops_report_distributions(project_root=self._project_root, limit=20)
        self._report_receipts = sync_ops_report_receipts(project_root=self._project_root, limit_per_type=20)[:20]
        self._capacity_forecasts = list_ops_capacity_forecasts(project_root=self._project_root, limit=20)
        self._capacity_followups = list_ops_capacity_followups(project_root=self._project_root, limit=20)
        self._asset_records = list_ops_asset_lifecycle_records(project_root=self._project_root, limit=30)
        self._asset_snapshots = list_ops_asset_lifecycle_snapshots(project_root=self._project_root, limit=10)
        self._asset_diffs = list_ops_asset_lifecycle_diffs(project_root=self._project_root, limit=20)
        self._impact_reports = list_ops_config_impact_reports(project_root=self._project_root, limit=20)
        self._approval_records = list_ops_config_change_approvals(project_root=self._project_root, limit=20)
        self._quick_fix_runs = list_ops_quick_fix_runs(project_root=self._project_root, limit=10)
        self._quick_fix_actions = list_ops_quick_fix_actions(project_root=self._project_root)
        self._release_reviews = list_model_release_effect_review_v2_reports(project_root=self._project_root, limit=20)
        self._fill_search_templates()
        self._fill_sync_metrics()
        self._fill_slow_queries()
        self._fill_inspection_runs()
        self._fill_ledger_health()
        self._fill_sla_reminders()
        self._fill_cold_restore_previews()
        self._fill_governance_trend()
        self._fill_safety_executions()
        self._fill_knowledge_articles()
        self._fill_root_cause_graphs()
        self._fill_investigation_records()
        self._fill_report_distributions()
        self._fill_report_receipts()
        self._fill_capacity_forecasts()
        self._fill_capacity_followups()
        self._fill_asset_lifecycle()
        self._fill_asset_diffs()
        self._fill_impact_reports()
        self._fill_approval_records()
        self._fill_quick_fix_runs()
        self._fill_quick_fix_actions()
        self._fill_release_reviews()
        self._status_lbl.setText("运维治理中心已刷新。")

    def _fill_dashboard(self, dashboard) -> None:
        cards = list(_value(dashboard, "cards", []) or [])
        keys = ("sqlite", "issues", "changes", "review", "hotwords")
        for index, key in enumerate(keys):
            card = cards[index] if index < len(cards) else None
            title_lbl, value_lbl, note_lbl = self._dashboard_labels.get(key, (None, None, None))
            if title_lbl is None:
                continue
            if card is None:
                title_lbl.setText("暂无统计")
                value_lbl.setText("-")
                note_lbl.setText("本次刷新未返回数据。")
                continue
            title_lbl.setText(str(_value(card, "标题", "")))
            value_lbl.setText(str(_value(card, "数值", "-")))
            note_lbl.setText(str(_value(card, "说明", "")))

    def apply_navigation_context(self, context: dict | None = None) -> None:
        context = dict(context or {})
        keyword = str(context.get("keyword") or context.get("query") or "")
        site = str(context.get("site_id") or context.get("site") or "")
        camera = str(context.get("camera_id") or context.get("camera") or "")
        status = str(context.get("status") or "")
        if keyword:
            self._search_edit.setText(keyword)
        if site:
            self._site_filter_edit.setText(site)
        if camera:
            self._camera_filter_edit.setText(camera)
        if status:
            self._status_filter_edit.setText(status)
        if keyword or site or camera or status:
            self._run_search()


install_ops_governance_center_sections(OpsGovernanceCenterPage)

def _resolve_receipt_selection(page: OpsGovernanceCenterPage):
    selected = selected_by_table(page._receipt_table, page._report_receipts, "receipt_id")
    if selected is None and page._report_receipts:
        return page._report_receipts[0]
    return selected


def _patched_mark_receipt_read(self) -> None:
    try:
        selected = _resolve_receipt_selection(self)
        if selected is None:
            ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
            return
        record = mark_ops_report_receipt_read(_value(selected, "receipt_id"), project_root=self._project_root)
        self._refresh_page()
        self._detail_text.setPlainText(format_receipt_detail(record))
        ToastNotification.show_message("报告回执已标记为已读。", level="OK", parent=self)
    except Exception as exc:
        ToastNotification.show_message(f"报告回执标记失败：{exc}", level="ERROR", parent=self)


def _patched_signoff_receipt(self) -> None:
    try:
        selected = _resolve_receipt_selection(self)
        if selected is None:
            ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
            return
        signer = self._receipt_signer_edit.text().strip() or "GUI"
        record = signoff_ops_report_receipt(
            _value(selected, "receipt_id"),
            project_root=self._project_root,
            signed_by=signer,
            note=self._investigation_note_edit.text().strip(),
        )
        self._refresh_page()
        self._detail_text.setPlainText(format_receipt_detail(record))
        ToastNotification.show_message("报告已签收。", level="OK", parent=self)
    except Exception as exc:
        ToastNotification.show_message(f"报告签收失败：{exc}", level="ERROR", parent=self)


def _patched_remind_receipt(self) -> None:
    try:
        selected = _resolve_receipt_selection(self)
        if selected is None:
            ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
            return
        record = remind_ops_report_receipt(
            _value(selected, "receipt_id"),
            project_root=self._project_root,
            note=self._investigation_note_edit.text().strip(),
        )
        self._refresh_page()
        self._detail_text.setPlainText(format_receipt_detail(record))
        ToastNotification.show_message("报告回执已催办。", level="OK", parent=self)
    except Exception as exc:
        ToastNotification.show_message(f"报告回执催办失败：{exc}", level="ERROR", parent=self)


OpsGovernanceCenterPage._mark_receipt_read = _patched_mark_receipt_read
OpsGovernanceCenterPage._signoff_receipt = _patched_signoff_receipt
OpsGovernanceCenterPage._remind_receipt = _patched_remind_receipt


__all__ = ["OpsGovernanceCenterPage"]
