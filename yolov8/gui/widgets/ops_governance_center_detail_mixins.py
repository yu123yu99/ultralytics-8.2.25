"""Detail interaction helpers for the ops governance center page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

from yolov8.gui.widgets.ops_governance_center_details import (
    value as _value,
    format_inspection_detail,
    format_health_detail,
    format_cold_preview_detail,
    format_trend_detail,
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
    format_review_detail,
)
from yolov8.gui.widgets.ops_governance_center_tables import selected_action, selected_by_table
from yolov8.gui.widgets.toast_notification import ToastNotification


class OpsGovernanceDetailMixin:
    """Selection details and report-opening behavior for the governance center."""

    def _show_metric_detail(self) -> None:
        item = selected_by_table(self._metric_table, self._sync_metrics, "metric_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "SQLite 同步可观测记录",
                    f"时间：{_value(item, 'finished_at')}",
                    f"模式：{_value(item, 'mode')}",
                    f"原因：{_value(item, 'reason') or '-'}",
                    f"状态：{_value(item, 'status')}",
                    f"耗时：{float(_value(item, 'duration_ms', 0.0)):.1f} ms",
                    f"增量文件：{_value(item, 'changed_file_count', 0)} / 扫描文件：{_value(item, 'scanned_file_count', 0)}",
                    f"记录数：{_value(item, 'record_count', 0)}",
                    f"SQLite体积：{_value(item, 'db_size_bytes', 0)} B",
                    f"失败原因：{_value(item, 'error') or '-'}",
                ]
            )
        )


    def _show_slow_query_detail(self) -> None:
        item = selected_by_table(self._slow_query_table, self._slow_queries, "query_id")
        if item is None:
            return
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "SQLite 慢查询记录",
                    f"时间：{_value(item, 'created_at')}",
                    f"关键字：{_value(item, 'query') or '-'}",
                    f"耗时：{float(_value(item, 'duration_ms', 0.0)):.1f} ms",
                    f"阈值：{float(_value(item, 'threshold_ms', 0.0)):.1f} ms",
                    f"结果数：{_value(item, 'result_count', 0)}",
                    f"筛选：{_value(item, 'filters', {})}",
                    f"摘要：{_value(item, 'summary')}",
                ]
            )
        )


    def _show_inspection_detail(self) -> None:
        item = selected_by_table(self._inspection_table, self._inspection_runs, "run_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_inspection_detail(item))


    def _show_health_detail(self) -> None:
        item = selected_by_table(self._health_table, self._ledger_health_advices, "advice_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_health_detail(item))


    def _show_sla_detail(self) -> None:
        item = selected_by_table(self._sla_table, self._sla_reminders, "reminder_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "审批 SLA 与提醒",
                    f"审批编号：{_value(item, 'approval_id')}",
                    f"SLA截止：{_value(item, 'due_at') or '-'}",
                    f"级别：{_value(item, 'severity')}",
                    f"标题：{_value(item, 'title')}",
                    f"摘要：{_value(item, 'summary')}",
                    "建议：",
                    *[f"- {text}" for text in (_value(item, "suggestions", []) or [])],
                ]
            )
        )


    def _show_cold_detail(self) -> None:
        item = selected_by_table(self._cold_table, self._cold_restore_previews, "preview_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_cold_preview_detail(item))


    def _show_trend_detail(self) -> None:
        latest = self._trend_snapshots[0] if self._trend_snapshots else None
        if latest is None:
            return
        self._last_open_path = _value(latest, "markdown_path")
        self._detail_text.setPlainText(format_trend_detail(latest))


    def _show_safety_detail(self) -> None:
        item = selected_by_table(self._safety_table, self._safety_executions, "execution_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_safety_execution_detail(item))


    def _show_knowledge_detail(self) -> None:
        item = selected_by_table(self._knowledge_table, self._knowledge_articles, "article_id")
        if item is None:
            return
        self._detail_text.setPlainText(format_knowledge_detail(item))


    def _show_root_cause_detail(self) -> None:
        item = selected_by_table(self._root_cause_table, self._root_cause_graphs, "graph_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_root_cause_detail(item))


    def _show_distribution_detail(self) -> None:
        item = selected_by_table(self._distribution_table, self._report_distributions, "distribution_id")
        if item is None:
            return
        self._last_open_path = _value(item, "report_path")
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "报告订阅与分发中心",
                    f"订阅：{_value(item, 'subscription_name')}",
                    f"报告类型：{_value(item, 'report_type')}",
                    f"状态：{_value(item, 'status')}",
                    f"目标范围：{_value(item, 'target_scope')}",
                    f"摘要：{_value(item, 'summary')}",
                    f"报告：{_value(item, 'report_path') or '-'}",
                ]
            )
        )


    def _show_capacity_detail(self) -> None:
        item = selected_by_table(self._capacity_table, self._capacity_forecasts, "forecast_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_capacity_detail(item))


    def _show_asset_detail(self) -> None:
        item = selected_by_table(self._asset_table, self._asset_records, "asset_id")
        if item is None:
            return
        self._detail_text.setPlainText(format_asset_detail(item))


    def _show_investigation_detail(self) -> None:
        item = selected_by_table(self._investigation_table, self._investigation_records, "investigation_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_investigation_detail(item))


    def _show_receipt_detail(self) -> None:
        item = selected_by_table(self._receipt_table, self._report_receipts, "receipt_id")
        if item is None:
            return
        self._last_open_path = _value(item, "report_path")
        self._detail_text.setPlainText(format_receipt_detail(item))


    def _show_capacity_followup_detail(self) -> None:
        item = selected_by_table(self._capacity_followup_table, self._capacity_followups, "followup_id")
        if item is None:
            return
        self._last_open_path = _value(item, "reference_path")
        self._detail_text.setPlainText(format_capacity_followup_detail(item))


    def _show_asset_diff_detail(self) -> None:
        item = selected_by_table(self._asset_diff_table, self._asset_diffs, "diff_id")
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        self._detail_text.setPlainText(format_asset_diff_detail(item))


    def _show_search_detail(self) -> None:
        item = selected_by_table(self._search_table, self._search_results, "result_id")
        if item is None:
            return
        self._last_open_path = _value(item, "reference_path")
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "全局运维搜索结果",
                    f"模块：{_value(item, 'module')}",
                    f"标题：{_value(item, 'title')}",
                    f"状态：{_value(item, 'status') or '-'}",
                    f"时间：{_value(item, 'occurred_at') or '-'}",
                    f"入口：{_value(item, 'target_page') or '-'}",
                    f"引用：{_value(item, 'reference_path') or '-'}",
                    f"命中：{_value(item, 'matched_text')}",
                    f"摘要：{_value(item, 'summary')}",
                ]
            )
        )


    def _show_impact_detail(self) -> None:
        item = selected_by_table(self._impact_table, self._impact_reports, "report_id")
        if item is not None:
            self._last_open_path = _value(item, "markdown_path")
            self._detail_text.setPlainText(format_impact_detail(item))


    def _show_approval_detail(self) -> None:
        item = selected_by_table(self._approval_table, self._approval_records, "approval_id")
        if item is not None:
            self._last_open_path = _value(item, "markdown_path")
            self._detail_text.setPlainText(format_approval_detail(item))


    def _show_fix_detail(self) -> None:
        selected = self._fix_table.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        lines = [
            "现场问题快速修复项",
            f"级别：{self._fix_table.item(row, 0).text()}",
            f"类别：{self._fix_table.item(row, 1).text()}",
            f"标题：{self._fix_table.item(row, 2).text()}",
            f"状态：{self._fix_table.item(row, 3).text()}",
            f"摘要：{self._fix_table.item(row, 4).text()}",
            f"建议：{self._fix_table.item(row, 5).text()}",
        ]
        self._detail_text.setPlainText("\n".join(lines))


    def _show_action_detail(self) -> None:
        item = selected_action(self._action_table, self._quick_fix_actions)
        if item is None:
            return
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "\u73b0\u573a\u95ee\u9898\u4e00\u952e\u4fee\u590d\u52a8\u4f5c",
                    f"\u7ea7\u522b\uff1a{_value(item, 'severity')}",
                    f"\u95ee\u9898\uff1a{_value(item, 'category')}",
                    f"\u52a8\u4f5c\uff1a{_value(item, 'title')}",
                    f"\u9700\u786e\u8ba4\uff1a{chr(26159) if _value(item, 'requires_confirmation', False) else chr(21542)}",
                    f"\u6458\u8981\uff1a{_value(item, 'summary')}",
                    f"\u5efa\u8bae\uff1a{_value(item, 'suggestion')}",
                ]
            )
        )


    def _show_review_detail(self) -> None:
        item = selected_by_table(self._review_table, self._release_reviews, "report_id")
        if item is not None:
            self._last_open_path = _value(item, "markdown_path")
            self._detail_text.setPlainText(format_review_detail(item))


    def _open_last_report(self) -> None:
        if not self._last_open_path:
            ToastNotification.show_message("暂无可打开的报告，请先生成报告或选择记录。", level="WARN", parent=self)
            return
        path = Path(self._last_open_path)
        if not path.exists():
            ToastNotification.show_message("报告路径不存在。", level="WARN", parent=self)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


__all__ = ["OpsGovernanceDetailMixin"]
