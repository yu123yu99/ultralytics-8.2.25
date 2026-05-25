"""Refresh and table population helpers for the ops policy orchestration page."""

from __future__ import annotations

import sys
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.ops_policy_orchestration_details import (
    build_policy_detail_text,
    format_digest_delivery_scope,
    format_digest_message_types,
    format_digest_template,
    value as _value,
)
from yolov8.utils.ops_feature_hub import (
    build_ops_policy_effect_leaderboard,
    build_ops_policy_trend_snapshot,
    list_ops_policy_approvals,
    list_ops_policy_approval_previews,
    list_ops_policy_digest_delivery_templates,
    list_ops_policy_digest_reports,
    list_ops_policy_digest_schedules,
    list_ops_policy_impact_analyses,
    list_ops_policy_orchestration_runs,
    list_ops_policy_rollbacks,
    list_ops_policy_rules,
    list_ops_policy_schedules,
    list_ops_policy_simulations,
)


def _refresh_callable(page, name: str, fallback: Callable) -> Callable:
    module = sys.modules.get(page.__class__.__module__)
    return getattr(module, name, fallback)


def _on_rule_selection_changed(self) -> None:
    self._active_detail_source = "rule"
    self._refresh_flow_template_combo()
    if not self._loading_editor:
        self._load_rule_editor(self._selected_rule())
    self._refresh_flow_snapshot()
    self._refresh_detail()

def _on_table_selection_changed(self, source: str) -> None:
    self._active_detail_source = source
    self._refresh_detail()

def _on_digest_schedule_selection_changed(self) -> None:
    self._active_detail_source = "digest_schedule"
    self._load_digest_schedule_editor(self._selected_digest_schedule())
    self._refresh_detail()

def _refresh_page(self) -> None:
    self._rules = list(_refresh_callable(self, "list_ops_policy_rules", list_ops_policy_rules)(project_root=self._project_root))
    self._refresh_flow_template_combo()
    self._runs = list(_refresh_callable(self, "list_ops_policy_orchestration_runs", list_ops_policy_orchestration_runs)(project_root=self._project_root, limit=100))
    self._schedules = list(_refresh_callable(self, "list_ops_policy_schedules", list_ops_policy_schedules)(project_root=self._project_root))
    current_template_id = self._selected_digest_template_id()
    self._digest_templates = list(_refresh_callable(self, "list_ops_policy_digest_delivery_templates", list_ops_policy_digest_delivery_templates)(project_root=self._project_root))
    self._refresh_digest_template_combo(current_template_id)
    self._digest_schedules = list(_refresh_callable(self, "list_ops_policy_digest_schedules", list_ops_policy_digest_schedules)(project_root=self._project_root))
    self._simulations = list(_refresh_callable(self, "list_ops_policy_simulations", list_ops_policy_simulations)(project_root=self._project_root, limit=50))
    self._rollbacks = list(_refresh_callable(self, "list_ops_policy_rollbacks", list_ops_policy_rollbacks)(project_root=self._project_root, limit=50))
    self._approval_previews = list(_refresh_callable(self, "list_ops_policy_approval_previews", list_ops_policy_approval_previews)(project_root=self._project_root, limit=50))
    self._approvals = list(_refresh_callable(self, "list_ops_policy_approvals", list_ops_policy_approvals)(project_root=self._project_root, limit=50))
    self._digests = list(_refresh_callable(self, "list_ops_policy_digest_reports", list_ops_policy_digest_reports)(project_root=self._project_root, limit=50))
    self._impact_analyses = list(_refresh_callable(self, "list_ops_policy_impact_analyses", list_ops_policy_impact_analyses)(project_root=self._project_root, limit=20))
    self._rule_leaderboard = list(
        _refresh_callable(self, "build_ops_policy_effect_leaderboard", build_ops_policy_effect_leaderboard)(project_root=self._project_root, days=30, group_by="rule", limit=20)
    )
    self._site_leaderboard = list(
        _refresh_callable(self, "build_ops_policy_effect_leaderboard", build_ops_policy_effect_leaderboard)(project_root=self._project_root, days=30, group_by="site", limit=20)
    )
    self._trend = _refresh_callable(self, "build_ops_policy_trend_snapshot", build_ops_policy_trend_snapshot)(project_root=self._project_root, days=7)
    self._impact = self._impact_analyses[0] if self._impact_analyses else None
    self._refresh_rule_table()
    self._refresh_run_table()
    self._refresh_schedule_table()
    self._refresh_digest_schedule_table()
    self._refresh_simulation_table()
    self._refresh_approval_preview_table()
    self._refresh_approval_table()
    self._refresh_digest_table()
    self._refresh_leaderboard_tables()
    self._refresh_rollback_table()
    self._refresh_trend_table()
    self._refresh_impact_table()
    self._refresh_flow_snapshot()
    for source, rows in (
        ("run", self._runs),
        ("approval", self._approvals),
        ("approval_preview", self._approval_previews),
        ("digest", self._digests),
        ("impact", self._impact_analyses),
        ("rollback", self._rollbacks),
        ("simulation", self._simulations),
        ("digest_schedule", self._digest_schedules),
        ("schedule", self._schedules),
        ("leaderboard_rule", self._rule_leaderboard),
        ("leaderboard_site", self._site_leaderboard),
        ("rule", self._rules),
    ):
        if rows:
            self._active_detail_source = source
            break
    enabled_count = sum(1 for item in self._rules if bool(_value(item, "enabled", False)))
    high_count = sum(1 for item in self._runs if _value(item, "severity", "") == "高")
    paused_count = int(_value(self._trend, "active_paused_site_count", 0))
    schedule_count = int(_value(self._trend, "schedule_count", 0))
    approval_count = len([item for item in self._approvals if _value(item, "status", "") == "待审批"])
    self._summary_lbl.setText(
        f"策略 {len(self._rules)} 条，启用 {enabled_count} 条；执行记录 {len(self._runs)} 条，"
        f"高风险 {high_count} 条；自动排程 {schedule_count} 条，待审批 {approval_count} 条，暂停同步 {paused_count} 个站点。"
    )
    self._refresh_detail()

def _refresh_rule_table(self) -> None:
    self._rule_table.setRowCount(len(self._rules))
    for row, rule in enumerate(self._rules):
        values = [
            _value(rule, "name", "-"),
            "是" if bool(_value(rule, "enabled", False)) else "否",
            str(_value(rule, "min_signal_count", 0)),
            str(_value(rule, "health_consecutive", 0)),
            str(_value(rule, "batch_failed_threshold", 0)),
            f"{_value(rule, 'cooldown_minutes', 0)} 分钟",
            "、".join(list(_value(rule, "actions", []) or [])),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(rule, "rule_id", "")))
            self._rule_table.setItem(row, col, item)
    if self._rules:
        self._rule_table.selectRow(0)
    else:
        self._load_rule_editor(None)

def _refresh_run_table(self) -> None:
    self._run_table.setRowCount(len(self._runs))
    for row, record in enumerate(self._runs):
        values = [
            _value(record, "executed_at", "-"),
            _value(record, "rule_name", "-"),
            _value(record, "status", "-"),
            _value(record, "severity", "-"),
            _value(record, "site_name", "-") or "全局",
            str(_value(record, "matched_signal_count", 0)),
            str(len(list(_value(record, "actions", []) or []))),
            _value(record, "summary", "-"),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "execution_id", "")))
            self._run_table.setItem(row, col, item)
    if self._runs:
        self._run_table.selectRow(0)

def _refresh_schedule_table(self) -> None:
    self._schedule_table.setRowCount(len(self._schedules))
    for row, record in enumerate(self._schedules):
        values = [
            _value(record, "schedule_id", "-"),
            "是" if bool(_value(record, "enabled", False)) else "否",
            f"{_value(record, 'interval_minutes', 0)} 分钟",
            "预演" if bool(_value(record, "dry_run", False)) else "执行",
            _value(record, "next_run_at", "-"),
            _value(record, "last_status", "-"),
            f"{_value(record, 'retry_count', 0)}/{_value(record, 'max_retries', 0)}",
            f"{_value(record, 'backoff_minutes', 0)} 分钟",
            _value(record, "last_error", ""),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            self._schedule_table.setItem(row, col, item)
    if self._schedules:
        self._schedule_table.selectRow(0)

def _refresh_digest_schedule_table(self) -> None:
    self._digest_schedule_table.setRowCount(len(self._digest_schedules))
    weekday_labels = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
    for row, record in enumerate(self._digest_schedules):
        period = "日报" if _value(record, "period_type", "") == "daily" else "周报"
        weekday_index = int(_value(record, "weekday", 0) or 0)
        time_text = f"{int(_value(record, 'hour', 9) or 9):02d}:{int(_value(record, 'minute', 0) or 0):02d}"
        if period == "周报":
            time_text = f"{weekday_labels[max(0, min(weekday_index, 6))]} {time_text}"
        values = [
            _value(record, "schedule_id", "-"),
            period,
            time_text,
            "是" if bool(_value(record, "enabled", False)) else "否",
            "是" if bool(_value(record, "auto_deliver", False)) else "否",
            format_digest_template(record),
            format_digest_delivery_scope(record),
            format_digest_message_types(record),
            _value(record, "next_run_at", "-"),
            _value(record, "last_status", "-"),
            _value(record, "last_delivery_status", "-"),
        ]
        for col, value in enumerate(values):
            self._digest_schedule_table.setItem(row, col, QTableWidgetItem(str(value)))
    if self._digest_schedules:
        self._digest_schedule_table.selectRow(0)

def _refresh_simulation_table(self) -> None:
    self._simulation_table.setRowCount(len(self._simulations))
    for row, record in enumerate(self._simulations):
        result = "会触发" if bool(_value(record, "would_trigger", False)) else "不触发"
        if bool(_value(record, "cooldown_blocked", False)):
            result = "冷却中"
        values = [
            _value(record, "rule_name", "-"),
            _value(record, "site_name", "-") or "全局",
            result,
            str(_value(record, "matched_signal_count", 0)),
            _value(record, "summary", "-"),
        ]
        for col, value in enumerate(values):
            self._simulation_table.setItem(row, col, QTableWidgetItem(str(value)))
    if self._simulations:
        self._simulation_table.selectRow(0)

def _refresh_approval_preview_table(self) -> None:
    self._approval_preview_table.setRowCount(len(self._approval_previews))
    for row, record in enumerate(self._approval_previews):
        blockers = list(_value(record, "blockers", []) or [])
        values = [
            _value(record, "generated_at", "-"),
            _value(record, "rule_name", "-"),
            _value(record, "site_name", "-") or "全局",
            "建议审批" if bool(_value(record, "approval_required", False)) else "暂不审批",
            "；".join(blockers) if blockers else "无",
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "markdown_path", "")))
            self._approval_preview_table.setItem(row, col, item)
    if self._approval_previews:
        self._approval_preview_table.selectRow(0)

def _refresh_approval_table(self) -> None:
    self._approval_table.setRowCount(len(self._approvals))
    for row, record in enumerate(self._approvals):
        values = [
            _value(record, "updated_at", "-") or _value(record, "created_at", "-"),
            _value(record, "rule_name", "-"),
            _value(record, "site_name", "-") or "全局",
            _value(record, "status", "-"),
            _value(record, "execution_summary", "") or _value(record, "summary", "-"),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "approval_id", "")))
            self._approval_table.setItem(row, col, item)
    if self._approvals:
        self._approval_table.selectRow(0)

def _refresh_digest_table(self) -> None:
    self._digest_table.setRowCount(len(self._digests))
    for row, record in enumerate(self._digests):
        period = "日报" if _value(record, "period_type", "") == "daily" else "周报"
        values = [
            _value(record, "generated_at", "-"),
            period,
            str(_value(record, "total_runs", 0)),
            str(_value(record, "high_risk_count", 0)),
            f"{_value(record, 'estimated_manual_minutes_saved', 0)} 分钟",
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "markdown_path", "")))
            self._digest_table.setItem(row, col, item)
    if self._digests:
        self._digest_table.selectRow(0)

def _refresh_leaderboard_tables(self) -> None:
    for table, rows, label_key in (
        (self._rule_leaderboard_table, self._rule_leaderboard, "scope_name"),
        (self._site_leaderboard_table, self._site_leaderboard, "scope_name"),
    ):
        table.setRowCount(len(rows))
        for row, record in enumerate(rows):
            values = [
                _value(record, label_key, "-"),
                f"{float(_value(record, 'hit_rate', 0.0) or 0.0):.1f}%",
                f"{float(_value(record, 'failure_rate', 0.0) or 0.0):.1f}%",
                f"{int(_value(record, 'estimated_manual_minutes_saved_7d', 0) or 0)} 分钟",
                f"{int(_value(record, 'estimated_manual_minutes_saved_30d', 0) or 0)} 分钟",
                f"{int(_value(record, 'manual_minutes_delta', 0) or 0):+d} 分钟",
                str(_value(record, 'rollback_count_30d', _value(record, 'rollback_count', 0))),
                str(_value(record, 'high_risk_count', 0)),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "scope_id", "")))
                table.setItem(row, col, item)
        if rows:
            table.selectRow(0)

def _refresh_rollback_table(self) -> None:
    self._rollback_table.setRowCount(len(self._rollbacks))
    for row, record in enumerate(self._rollbacks):
        values = [
            _value(record, "rolled_back_at", "-"),
            _value(record, "rollback_type", "-"),
            _value(record, "status", "-"),
            _value(record, "site_name", "-") or _value(record, "site_id", "-") or "全局",
            _value(record, "summary", "-"),
        ]
        for col, value in enumerate(values):
            self._rollback_table.setItem(row, col, QTableWidgetItem(str(value)))
    if self._rollbacks:
        self._rollback_table.selectRow(0)

def _refresh_trend_table(self) -> None:
    rows = list(_value(self._trend, "daily_rows", []) or [])
    self._trend_table.setRowCount(len(rows))
    for row, item in enumerate(rows):
        values = [
            item.get("date", "-"),
            item.get("total", 0),
            item.get("executed", 0),
            item.get("dry_run", 0),
            item.get("high", 0),
            item.get("rollbacks", 0),
        ]
        for col, value in enumerate(values):
            self._trend_table.setItem(row, col, QTableWidgetItem(str(value)))

def _refresh_impact_table(self) -> None:
    rows = list(self._impact_analyses or ([] if self._impact is None else [self._impact]))
    self._impact_table.setRowCount(len(rows))
    for row, record in enumerate(rows):
        values = [
            _value(record, "generated_at", "-"),
            str(_value(record, "executed_count", 0)),
            str(_value(record, "high_risk_handled", 0)),
            f"{_value(record, 'estimated_manual_minutes_saved', 0)} 分钟",
            str(_value(record, "estimated_risk_reduction", 0.0)),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(_value(record, "markdown_path", "")))
            self._impact_table.setItem(row, col, item)
    if rows:
        self._impact_table.selectRow(0)

def _refresh_detail(self) -> None:
    text, last_open_path = build_policy_detail_text(
        rule=self._selected_rule(),
        record=self._selected_run(),
        schedule=self._selected_schedule(),
        digest_schedule=self._selected_digest_schedule(),
        simulation=self._selected_simulation(),
        approval_preview=self._selected_approval_preview(),
        approval=self._selected_approval(),
        digest=self._selected_digest(),
        rollback=self._selected_rollback(),
        rule_leaderboard=self._selected_rule_leaderboard(),
        site_leaderboard=self._selected_site_leaderboard(),
        impact=self._selected_impact() or self._impact,
        active_source=self._active_detail_source,
        flow_snapshot=self._flow_snapshot,
        trend=self._trend,
        last_open_path=self._last_open_path,
    )
    self._last_open_path = last_open_path
    self._detail_text.setPlainText(text)
    self._status_lbl.setText("\u7b56\u7565\u7f16\u6392\u9875\u9762\u5df2\u5237\u65b0\uff0c\u53ef\u6253\u5f00\u5f53\u524d\u9009\u4e2d\u62a5\u544a\u3002")


_REFRESH_METHODS = (
    "_on_rule_selection_changed",
    "_on_table_selection_changed",
    "_on_digest_schedule_selection_changed",
    "_refresh_page",
    "_refresh_rule_table",
    "_refresh_run_table",
    "_refresh_schedule_table",
    "_refresh_digest_schedule_table",
    "_refresh_simulation_table",
    "_refresh_approval_preview_table",
    "_refresh_approval_table",
    "_refresh_digest_table",
    "_refresh_leaderboard_tables",
    "_refresh_rollback_table",
    "_refresh_trend_table",
    "_refresh_impact_table",
    "_refresh_detail",
)


def install_ops_policy_orchestration_refresh(page_cls) -> None:
    for name in _REFRESH_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_ops_policy_orchestration_refresh"]
