"""Table filling helpers for the ops governance center page."""

from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.ops_governance_center_details import value as _value
from yolov8.gui.widgets.ops_governance_center_tables import set_item


class OpsGovernanceFillMixin:
    """Populate governance center tables from already-loaded page state."""

    def _fill_search_templates(self) -> None:
        current = str(self._template_combo.currentData() or "")
        self._template_combo.blockSignals(True)
        self._template_combo.clear()
        self._template_combo.addItem("请选择模板", "")
        for item in self._search_templates:
            label = f"{_value(item, 'group_name', '默认分组')} / {_value(item, 'name')}"
            if _value(item, "shared", False):
                label += "（共享）"
            self._template_combo.addItem(label, _value(item, "template_id"))
        if current:
            index = self._template_combo.findData(current)
            if index >= 0:
                self._template_combo.setCurrentIndex(index)
        self._template_combo.blockSignals(False)


    def _fill_sync_metrics(self) -> None:
        self._metric_table.setRowCount(0)
        for row, item in enumerate(self._sync_metrics):
            self._metric_table.insertRow(row)
            set_item(self._metric_table, row, 0, _value(item, "finished_at"), _value(item, "metric_id"))
            set_item(self._metric_table, row, 1, _value(item, "mode"))
            set_item(self._metric_table, row, 2, _value(item, "status"))
            set_item(self._metric_table, row, 3, f"{float(_value(item, 'duration_ms', 0.0)):.1f} ms")
            set_item(self._metric_table, row, 4, f"{_value(item, 'changed_file_count', 0)}/{_value(item, 'scanned_file_count', 0)}")
            set_item(self._metric_table, row, 5, f"{_value(item, 'record_count', 0)} / {_value(item, 'db_size_bytes', 0)} B")


    def _fill_slow_queries(self) -> None:
        self._slow_query_table.setRowCount(0)
        for row, item in enumerate(self._slow_queries):
            self._slow_query_table.insertRow(row)
            set_item(self._slow_query_table, row, 0, _value(item, "created_at"), _value(item, "query_id"))
            set_item(self._slow_query_table, row, 1, f"{float(_value(item, 'duration_ms', 0.0)):.1f} ms")
            set_item(self._slow_query_table, row, 2, _value(item, "query") or "-")
            set_item(self._slow_query_table, row, 3, _value(item, "result_count", 0))
            set_item(self._slow_query_table, row, 4, _value(item, "summary"))


    def _fill_inspection_runs(self) -> None:
        self._inspection_table.setRowCount(0)
        for row, item in enumerate(self._inspection_runs):
            self._inspection_table.insertRow(row)
            set_item(self._inspection_table, row, 0, _value(item, "generated_at"), _value(item, "run_id"))
            set_item(self._inspection_table, row, 1, _value(item, "risk_level"))
            set_item(self._inspection_table, row, 2, _value(item, "status"))
            set_item(self._inspection_table, row, 3, _value(item, "issue_count", 0))
            set_item(self._inspection_table, row, 4, _value(item, "slow_query_count", 0))
            set_item(self._inspection_table, row, 5, _value(item, "summary"))


    def _fill_ledger_health(self) -> None:
        self._health_table.setRowCount(0)
        for row, item in enumerate(self._ledger_health_advices):
            self._health_table.insertRow(row)
            set_item(self._health_table, row, 0, _value(item, "generated_at"), _value(item, "advice_id"))
            set_item(self._health_table, row, 1, _value(item, "status"))
            set_item(self._health_table, row, 2, _value(item, "risk_level"))
            set_item(self._health_table, row, 3, _value(item, "slow_query_count", 0))
            set_item(self._health_table, row, 4, _value(item, "failed_sync_count", 0))
            set_item(self._health_table, row, 5, "；".join(_value(item, "recommended_actions", []) or []))


    def _fill_sla_reminders(self) -> None:
        self._sla_table.setRowCount(0)
        for row, item in enumerate(self._sla_reminders):
            self._sla_table.insertRow(row)
            set_item(self._sla_table, row, 0, _value(item, "created_at"), _value(item, "reminder_id"))
            set_item(self._sla_table, row, 1, _value(item, "approval_id"))
            set_item(self._sla_table, row, 2, _value(item, "severity"))
            set_item(self._sla_table, row, 3, _value(item, "due_at") or "-")
            set_item(self._sla_table, row, 4, _value(item, "title"))
            set_item(self._sla_table, row, 5, _value(item, "summary"))


    def _fill_cold_restore_previews(self) -> None:
        self._cold_table.setRowCount(0)
        for row, item in enumerate(self._cold_restore_previews):
            self._cold_table.insertRow(row)
            set_item(self._cold_table, row, 0, _value(item, "generated_at"), _value(item, "preview_id"))
            set_item(self._cold_table, row, 1, _value(item, "keyword") or "-")
            set_item(self._cold_table, row, 2, _value(item, "month") or "-")
            set_item(self._cold_table, row, 3, _value(item, "item_count", 0))
            set_item(self._cold_table, row, 4, _value(item, "restore_dir") or "-")


    def _fill_governance_trend(self) -> None:
        self._trend_table.setRowCount(0)
        latest = self._trend_snapshots[0] if self._trend_snapshots else None
        points = list(_value(latest, "points", []) or []) if latest else []
        for row, item in enumerate(points):
            self._trend_table.insertRow(row)
            set_item(self._trend_table, row, 0, _value(item, "date"), _value(latest, "trend_id", ""))
            set_item(self._trend_table, row, 1, f"{float(_value(item, 'avg_sync_duration_ms', 0.0)):.1f} ms")
            set_item(self._trend_table, row, 2, _value(item, "slow_query_count", 0))
            set_item(self._trend_table, row, 3, _value(item, "failed_sync_count", 0))
            set_item(self._trend_table, row, 4, _value(item, "pending_approval_count", 0))
            set_item(self._trend_table, row, 5, f"{int(_value(item, 'compression_bytes', 0))} B")


    def _fill_safety_executions(self) -> None:
        self._safety_table.setRowCount(0)
        for row, item in enumerate(self._safety_executions):
            self._safety_table.insertRow(row)
            set_item(self._safety_table, row, 0, _value(item, "executed_at"), _value(item, "execution_id"))
            set_item(self._safety_table, row, 1, _value(item, "title") or _value(item, "action_key"))
            set_item(self._safety_table, row, 2, _value(item, "status"))
            set_item(self._safety_table, row, 3, f"{_value(item, 'risk_level')} / {float(_value(item, 'risk_score', 0.0)):.1f}")
            set_item(self._safety_table, row, 4, "是" if _value(item, "confirmed", False) else "否")
            set_item(self._safety_table, row, 5, _value(item, "summary"))


    def _fill_knowledge_articles(self) -> None:
        self._knowledge_table.setRowCount(0)
        for row, item in enumerate(self._knowledge_articles):
            self._knowledge_table.insertRow(row)
            set_item(self._knowledge_table, row, 0, _value(item, "category"), _value(item, "article_id"))
            set_item(self._knowledge_table, row, 1, _value(item, "issue_type"))
            set_item(self._knowledge_table, row, 2, _value(item, "title"))
            set_item(self._knowledge_table, row, 3, "、".join(_value(item, "tags", []) or []))
            set_item(self._knowledge_table, row, 4, "；".join((_value(item, "steps", []) or [])[:2]))


    def _fill_root_cause_graphs(self) -> None:
        self._root_cause_table.setRowCount(0)
        for row, item in enumerate(self._root_cause_graphs):
            self._root_cause_table.insertRow(row)
            set_item(self._root_cause_table, row, 0, _value(item, "generated_at"), _value(item, "graph_id"))
            set_item(self._root_cause_table, row, 1, _value(item, "risk_level"))
            set_item(self._root_cause_table, row, 2, len(_value(item, "nodes", []) or []))
            set_item(self._root_cause_table, row, 3, len(_value(item, "edges", []) or []))
            set_item(self._root_cause_table, row, 4, _value(item, "summary"))


    def _fill_report_distributions(self) -> None:
        self._distribution_table.setRowCount(0)
        for row, item in enumerate(self._report_distributions):
            self._distribution_table.insertRow(row)
            set_item(self._distribution_table, row, 0, _value(item, "delivered_at"), _value(item, "distribution_id"))
            set_item(self._distribution_table, row, 1, _value(item, "subscription_name"))
            set_item(self._distribution_table, row, 2, _value(item, "report_type"))
            set_item(self._distribution_table, row, 3, _value(item, "status"))
            set_item(self._distribution_table, row, 4, _value(item, "summary"))


    def _fill_capacity_forecasts(self) -> None:
        self._capacity_table.setRowCount(0)
        for row, item in enumerate(self._capacity_forecasts):
            self._capacity_table.insertRow(row)
            set_item(self._capacity_table, row, 0, _value(item, "generated_at"), _value(item, "forecast_id"))
            set_item(self._capacity_table, row, 1, _value(item, "risk_level"))
            set_item(self._capacity_table, row, 2, f"{int(_value(item, 'total_bytes', 0))} B")
            set_item(self._capacity_table, row, 3, f"{int(_value(item, 'predicted_30d_bytes', 0))} B")
            set_item(self._capacity_table, row, 4, f"{_value(item, 'recommended_retention_days', 30)} 天")
            set_item(self._capacity_table, row, 5, _value(item, "summary"))


    def _fill_asset_lifecycle(self) -> None:
        self._asset_table.setRowCount(0)
        for row, item in enumerate(self._asset_records):
            self._asset_table.insertRow(row)
            set_item(self._asset_table, row, 0, _value(item, "asset_type"), _value(item, "asset_id"))
            set_item(self._asset_table, row, 1, _value(item, "asset_name"))
            set_item(self._asset_table, row, 2, _value(item, "status"))
            set_item(self._asset_table, row, 3, _value(item, "version") or "-")
            set_item(self._asset_table, row, 4, _value(item, "updated_at") or "-")
            set_item(self._asset_table, row, 5, _value(item, "summary"))


    def _fill_investigation_records(self) -> None:
        self._investigation_table.setRowCount(0)
        for row, item in enumerate(self._investigation_records):
            self._investigation_table.insertRow(row)
            set_item(self._investigation_table, row, 0, _value(item, "updated_at"), _value(item, "investigation_id"))
            set_item(self._investigation_table, row, 1, _value(item, "title"))
            set_item(self._investigation_table, row, 2, _value(item, "status"))
            set_item(self._investigation_table, row, 3, _value(item, "keyword") or "-")
            set_item(self._investigation_table, row, 4, _value(item, "conclusion") or "-")


    def _fill_report_receipts(self) -> None:
        self._receipt_table.setRowCount(0)
        for row, item in enumerate(self._report_receipts):
            self._receipt_table.insertRow(row)
            set_item(self._receipt_table, row, 0, _value(item, "generated_at"), _value(item, "receipt_id"))
            set_item(self._receipt_table, row, 1, _value(item, "report_type"))
            set_item(self._receipt_table, row, 2, _value(item, "signoff_status"))
            set_item(self._receipt_table, row, 3, _value(item, "read_count", 0))
            set_item(self._receipt_table, row, 4, _value(item, "reminder_count", 0))
            set_item(self._receipt_table, row, 5, _value(item, "summary"))


    def _fill_capacity_followups(self) -> None:
        self._capacity_followup_table.setRowCount(0)
        for row, item in enumerate(self._capacity_followups):
            self._capacity_followup_table.insertRow(row)
            set_item(self._capacity_followup_table, row, 0, _value(item, "created_at"), _value(item, "followup_id"))
            set_item(self._capacity_followup_table, row, 1, _value(item, "title"))
            set_item(self._capacity_followup_table, row, 2, _value(item, "severity"))
            set_item(self._capacity_followup_table, row, 3, _value(item, "status"))
            set_item(self._capacity_followup_table, row, 4, _value(item, "summary"))
            set_item(self._capacity_followup_table, row, 5, _value(item, "suggestion"))


    def _fill_asset_diffs(self) -> None:
        self._asset_diff_table.setRowCount(0)
        for row, item in enumerate(self._asset_diffs):
            self._asset_diff_table.insertRow(row)
            set_item(self._asset_diff_table, row, 0, _value(item, "generated_at"), _value(item, "diff_id"))
            set_item(self._asset_diff_table, row, 1, _value(item, "current_snapshot_id"))
            set_item(self._asset_diff_table, row, 2, _value(item, "previous_snapshot_id"))
            set_item(self._asset_diff_table, row, 3, _value(item, "added_count", 0))
            set_item(self._asset_diff_table, row, 4, _value(item, "changed_count", 0))
            set_item(self._asset_diff_table, row, 5, _value(item, "removed_count", 0))


    def _fill_search_results(self) -> None:
        self._search_table.setRowCount(0)
        for row, item in enumerate(self._search_results):
            self._search_table.insertRow(row)
            set_item(self._search_table, row, 0, _value(item, "module"), _value(item, "result_id"))
            set_item(self._search_table, row, 1, _value(item, "title"))
            set_item(self._search_table, row, 2, _value(item, "status") or "-")
            set_item(self._search_table, row, 3, _value(item, "occurred_at") or "-")
            set_item(self._search_table, row, 4, _value(item, "matched_text"))
            set_item(self._search_table, row, 5, _value(item, "target_page") or "-")


    def _fill_impact_reports(self) -> None:
        self._impact_table.setRowCount(0)
        for row, item in enumerate(self._impact_reports):
            self._impact_table.insertRow(row)
            set_item(self._impact_table, row, 0, _value(item, "generated_at"), _value(item, "report_id"))
            set_item(self._impact_table, row, 1, _value(item, "change_type"))
            set_item(self._impact_table, row, 2, _value(item, "target") or "-")
            set_item(self._impact_table, row, 3, _value(item, "risk_level"))
            set_item(self._impact_table, row, 4, _value(item, "summary"))
            set_item(self._impact_table, row, 5, "；".join(_value(item, "suggestions", []) or []))


    def _fill_approval_records(self) -> None:
        self._approval_table.setRowCount(0)
        for row, item in enumerate(self._approval_records):
            self._approval_table.insertRow(row)
            set_item(self._approval_table, row, 0, _value(item, "updated_at"), _value(item, "approval_id"))
            set_item(self._approval_table, row, 1, _value(item, "change_type"))
            set_item(self._approval_table, row, 2, _value(item, "target") or "-")
            set_item(self._approval_table, row, 3, _value(item, "risk_level"))
            set_item(self._approval_table, row, 4, _value(item, "status"))
            set_item(self._approval_table, row, 5, _value(item, "execution_summary") or _value(item, "preview_summary"))


    def _fill_quick_fix_runs(self) -> None:
        self._fix_table.setRowCount(0)
        latest = self._quick_fix_runs[0] if self._quick_fix_runs else None
        issues = list(_value(latest, "issues", []) or []) if latest else []
        for row, item in enumerate(issues):
            self._fix_table.insertRow(row)
            set_item(self._fix_table, row, 0, _value(item, "severity"), _value(item, "issue_id"))
            set_item(self._fix_table, row, 1, _value(item, "category"))
            set_item(self._fix_table, row, 2, _value(item, "title"))
            set_item(self._fix_table, row, 3, _value(item, "status"))
            set_item(self._fix_table, row, 4, _value(item, "summary"))
            set_item(self._fix_table, row, 5, _value(item, "suggestion"))


    def _fill_quick_fix_actions(self) -> None:
        self._action_table.setRowCount(0)
        for row, item in enumerate(self._quick_fix_actions):
            self._action_table.insertRow(row)
            action_id = f"{_value(item, 'issue_id')}|{_value(item, 'action_key')}"
            set_item(self._action_table, row, 0, _value(item, "severity"), action_id)
            set_item(self._action_table, row, 1, _value(item, "category"))
            set_item(self._action_table, row, 2, _value(item, "title"))
            set_item(self._action_table, row, 3, "是" if _value(item, "requires_confirmation", False) else "否")
            set_item(self._action_table, row, 4, _value(item, "summary"))
            set_item(self._action_table, row, 5, _value(item, "suggestion"))


    def _fill_release_reviews(self) -> None:
        self._review_table.setRowCount(0)
        for row, item in enumerate(self._release_reviews):
            self._review_table.insertRow(row)
            set_item(self._review_table, row, 0, _value(item, "generated_at"), _value(item, "report_id"))
            set_item(self._review_table, row, 1, Path(str(_value(item, "model_path") or "-")).name)
            set_item(self._review_table, row, 2, _value(item, "verdict"))
            set_item(self._review_table, row, 3, _value(item, "keep_recommendation"))
            set_item(self._review_table, row, 4, f"{float(_value(item, 'fps_delta', 0.0)):+.2f}")
            set_item(self._review_table, row, 5, f"{int(_value(item, 'alert_delta', 0)):+d}")


__all__ = ["OpsGovernanceFillMixin"]
