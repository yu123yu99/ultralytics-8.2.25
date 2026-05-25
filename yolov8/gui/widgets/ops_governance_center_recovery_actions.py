"""Recovery, safety, knowledge, receipt, capacity, and asset actions for the governance center."""

from __future__ import annotations

from yolov8.gui.widgets.ops_governance_center_action_base import OpsGovernanceCallableMixin
from yolov8.gui.widgets.ops_governance_center_action_deps import (
    _value,
    format_cold_preview_detail,
    format_trend_detail,
    format_safety_preview_detail,
    format_safety_execution_detail,
    format_root_cause_detail,
    format_capacity_detail,
    format_asset_diff_detail,
    format_investigation_detail,
    format_receipt_detail,
    selected_by_table,
    ToastNotification,
    build_ops_asset_lifecycle_snapshot,
    build_ops_governance_trend_snapshot,
    build_ops_root_cause_graph,
    compare_ops_asset_lifecycle_snapshots,
    dispatch_ops_report_subscriptions,
    execute_ops_center_cold_restore,
    execute_ops_governance_safety_action,
    generate_ops_capacity_forecast,
    list_ops_asset_lifecycle_diffs,
    list_ops_capacity_followups,
    list_ops_knowledge_articles,
    mark_ops_report_receipt_read,
    preview_ops_center_cold_restore,
    preview_ops_governance_safety_action,
    remind_ops_report_receipt,
    review_ops_root_cause_investigation,
    refresh_ops_knowledge_base,
    run_ops_capacity_followups,
    run_ops_knowledge_auto_learning,
    save_ops_report_subscription,
    save_ops_root_cause_investigation,
    search_ops_knowledge_base,
    signoff_ops_report_receipt,
    sync_ops_report_receipts,
)


class OpsGovernanceRecoveryActionMixin(OpsGovernanceCallableMixin):
    """Recovery, safety, knowledge, receipt, capacity, and asset actions for the governance center."""

    def _preview_cold_restore(self) -> None:
        try:
            preview = self._governance_callable("preview_ops_center_cold_restore", preview_ops_center_cold_restore)(
                project_root=self._project_root,
                keyword=self._cold_keyword_edit.text().strip(),
                month=self._cold_month_edit.text().strip(),
                limit=20,
            )
            self._last_open_path = preview.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_cold_preview_detail(preview))
            ToastNotification.show_message("冷数据恢复预览已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"冷数据恢复预览失败：{exc}", level="ERROR", parent=self)


    def _execute_cold_restore(self) -> None:
        try:
            selected_preview = selected_by_table(self._cold_table, self._cold_restore_previews, "preview_id")
            if selected_preview is None and self._cold_restore_previews:
                selected_preview = self._cold_restore_previews[0]
            preview_id = _value(selected_preview, "preview_id") if selected_preview is not None else ""
            record = self._governance_callable("execute_ops_center_cold_restore", execute_ops_center_cold_restore)(
                project_root=self._project_root,
                preview_id=preview_id,
                keyword=self._cold_keyword_edit.text().strip(),
                month=self._cold_month_edit.text().strip(),
                limit=20,
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(
                "\n".join(["冷数据恢复向导", f"摘要：{record.summary}", f"临时查看区：{record.restore_dir}", f"报告：{record.markdown_path}"])
            )
            ToastNotification.show_message("冷数据已恢复到临时查看区。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"冷数据恢复失败：{exc}", level="ERROR", parent=self)


    def _build_governance_trend(self) -> None:
        try:
            snapshot = self._governance_callable("build_ops_governance_trend_snapshot", build_ops_governance_trend_snapshot)(project_root=self._project_root, days=self._trend_days_spin.value())
            self._last_open_path = snapshot.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_trend_detail(snapshot))
            ToastNotification.show_message("治理趋势图表已刷新。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"治理趋势刷新失败：{exc}", level="ERROR", parent=self)


    def _preview_safety_action(self) -> None:
        try:
            preview = self._governance_callable("preview_ops_governance_safety_action", preview_ops_governance_safety_action)(
                str(self._safety_action_combo.currentData() or ""),
                project_root=self._project_root,
                target=self._target_edit.text().strip() or self._cold_keyword_edit.text().strip(),
            )
            self._last_open_path = preview.markdown_path
            self._detail_text.setPlainText(format_safety_preview_detail(preview))
            ToastNotification.show_message("治理安全阀预演已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"治理安全阀预演失败：{exc}", level="ERROR", parent=self)


    def _execute_safety_action(self) -> None:
        try:
            record = self._governance_callable("execute_ops_governance_safety_action", execute_ops_governance_safety_action)(
                str(self._safety_action_combo.currentData() or ""),
                project_root=self._project_root,
                confirmed=self._confirm_action_check.isChecked(),
                target=self._target_edit.text().strip() or self._cold_keyword_edit.text().strip(),
                note="由运维治理中心确认执行。",
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_safety_execution_detail(record))
            ToastNotification.show_message(f"治理安全阀执行结果：{record.status}", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"治理安全阀执行失败：{exc}", level="ERROR", parent=self)


    def _refresh_knowledge_base(self) -> None:
        try:
            records = self._governance_callable("refresh_ops_knowledge_base", refresh_ops_knowledge_base)(project_root=self._project_root)
            self._knowledge_articles = records[:20]
            self._fill_knowledge_articles()
            self._detail_text.setPlainText(f"运维知识库与修复手册已刷新：{len(records)} 条。")
            ToastNotification.show_message("运维知识库已刷新。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"运维知识库刷新失败：{exc}", level="ERROR", parent=self)


    def _search_knowledge_base(self) -> None:
        try:
            query = self._search_edit.text().strip() or self._target_edit.text().strip()
            self._knowledge_articles = self._governance_callable("search_ops_knowledge_base", search_ops_knowledge_base)(query, project_root=self._project_root, limit=20)
            self._fill_knowledge_articles()
            self._detail_text.setPlainText(f"修复方案查询完成：{len(self._knowledge_articles)} 条。")
        except Exception as exc:
            ToastNotification.show_message(f"修复方案查询失败：{exc}", level="ERROR", parent=self)


    def _build_root_cause_graph(self) -> None:
        try:
            graph = self._governance_callable("build_ops_root_cause_graph", build_ops_root_cause_graph)(
                project_root=self._project_root,
                keyword=self._search_edit.text().strip() or self._target_edit.text().strip(),
                days=self._trend_days_spin.value(),
            )
            self._last_open_path = graph.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_root_cause_detail(graph))
            ToastNotification.show_message("异常根因关系图已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"异常根因关系图生成失败：{exc}", level="ERROR", parent=self)


    def _save_report_subscription(self) -> None:
        try:
            report_type = str(self._report_type_combo.currentData() or "")
            types = [report_type] if report_type else ["治理日报", "周报月报", "验收报告", "批量任务报告"]
            record = self._governance_callable("save_ops_report_subscription", save_ops_report_subscription)(
                self._template_group_edit.text().strip() or "默认报告订阅",
                project_root=self._project_root,
                report_types=types,
                site_group=self._template_site_group_edit.text().strip() or "全部站点",
                risk_level=str(self._risk_filter_combo.currentData() or "全部风险") or "全部风险",
                note="由运维治理中心保存。",
            )
            self._detail_text.setPlainText(f"报告订阅已保存：{record.name}，报告类型：{'、'.join(record.report_types)}。")
            ToastNotification.show_message("报告订阅已保存。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"报告订阅保存失败：{exc}", level="ERROR", parent=self)


    def _dispatch_reports(self) -> None:
        try:
            records = self._governance_callable("dispatch_ops_report_subscriptions", dispatch_ops_report_subscriptions)(
                project_root=self._project_root,
                report_type=str(self._report_type_combo.currentData() or ""),
                force=True,
            )
            self._refresh_page()
            self._detail_text.setPlainText(f"报告订阅分发完成：{len(records)} 条。")
            ToastNotification.show_message("报告订阅分发已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"报告订阅分发失败：{exc}", level="ERROR", parent=self)


    def _generate_capacity_forecast(self) -> None:
        try:
            record = self._governance_callable("generate_ops_capacity_forecast", generate_ops_capacity_forecast)(project_root=self._project_root, days=self._trend_days_spin.value())
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_capacity_detail(record))
            ToastNotification.show_message("容量预测与保留策略推荐已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"容量预测生成失败：{exc}", level="ERROR", parent=self)


    def _refresh_asset_lifecycle(self) -> None:
        try:
            records = self._governance_callable("build_ops_asset_lifecycle_snapshot", build_ops_asset_lifecycle_snapshot)(project_root=self._project_root)
            self._asset_records = records[:30]
            self._fill_asset_lifecycle()
            self._detail_text.setPlainText(f"现场资产生命周期台账已刷新：{len(records)} 条。")
            ToastNotification.show_message("现场资产生命周期台账已刷新。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"资产生命周期刷新失败：{exc}", level="ERROR", parent=self)


    def _run_knowledge_auto_learning(self) -> None:
        try:
            record = self._governance_callable("run_ops_knowledge_auto_learning", run_ops_knowledge_auto_learning)(project_root=self._project_root)
            self._knowledge_articles = self._governance_callable("list_ops_knowledge_articles", list_ops_knowledge_articles)(project_root=self._project_root, limit=20)
            self._fill_knowledge_articles()
            self._last_open_path = _value(record, "markdown_path")
            self._detail_text.setPlainText(
                "\n".join(
                    [
                        "知识库自动学习",
                        f"新增/更新条目：{_value(record, 'article_count', 0)}",
                        f"摘要：{_value(record, 'summary')}",
                        "高频条目：",
                        *[f"- {text}" for text in (_value(record, "top_titles", []) or [])],
                    ]
                )
            )
            ToastNotification.show_message("知识库自动学习已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"知识库自动学习失败：{exc}", level="ERROR", parent=self)


    def _save_investigation_session(self) -> None:
        try:
            selected = selected_by_table(self._root_cause_table, self._root_cause_graphs, "graph_id")
            record = self._governance_callable("save_ops_root_cause_investigation", save_ops_root_cause_investigation)(
                self._investigation_title_edit.text().strip() or "根因图调查单",
                project_root=self._project_root,
                graph_id=_value(selected, "graph_id") if selected is not None else "",
                keyword=self._search_edit.text().strip() or self._target_edit.text().strip(),
                note=self._investigation_note_edit.text().strip(),
                status="待复盘",
            )
            self._last_open_path = _value(record, "markdown_path")
            self._refresh_page()
            self._detail_text.setPlainText(format_investigation_detail(record))
            ToastNotification.show_message("调查单已保存。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"调查单保存失败：{exc}", level="ERROR", parent=self)


    def _review_investigation_session(self) -> None:
        try:
            selected = selected_by_table(self._investigation_table, self._investigation_records, "investigation_id")
            if selected is None:
                ToastNotification.show_message("请先选择一条调查单。", level="WARN", parent=self)
                return
            note = self._investigation_note_edit.text().strip()
            record = self._governance_callable("review_ops_root_cause_investigation", review_ops_root_cause_investigation)(
                _value(selected, "investigation_id"),
                project_root=self._project_root,
                conclusion=note or "已完成复盘",
                note=note,
                status="已复盘",
            )
            self._last_open_path = _value(record, "markdown_path")
            self._refresh_page()
            self._detail_text.setPlainText(format_investigation_detail(record))
            ToastNotification.show_message("调查单已复盘。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"调查单复盘失败：{exc}", level="ERROR", parent=self)


    def _refresh_report_receipts(self) -> None:
        try:
            self._report_receipts = self._governance_callable("sync_ops_report_receipts", sync_ops_report_receipts)(project_root=self._project_root, limit_per_type=20)[:20]
            self._fill_report_receipts()
            self._detail_text.setPlainText(f"报告签收与回执中心已刷新，共 {len(self._report_receipts)} 条。")
            ToastNotification.show_message("报告回执已刷新。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"报告回执刷新失败：{exc}", level="ERROR", parent=self)


    def _mark_receipt_read(self) -> None:
        try:
            selected = selected_by_table(self._receipt_table, self._report_receipts, "receipt_id")
            if selected is None:
                ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
                return
            record = self._governance_callable("mark_ops_report_receipt_read", mark_ops_report_receipt_read)(_value(selected, "receipt_id"), project_root=self._project_root)
            self._refresh_page()
            self._detail_text.setPlainText(format_receipt_detail(record))
            ToastNotification.show_message("报告回执已标记为已读。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"报告回执标记失败：{exc}", level="ERROR", parent=self)


    def _signoff_receipt(self) -> None:
        try:
            selected = selected_by_table(self._receipt_table, self._report_receipts, "receipt_id")
            if selected is None:
                ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
                return
            signer = self._receipt_signer_edit.text().strip() or "GUI"
            record = self._governance_callable("signoff_ops_report_receipt", signoff_ops_report_receipt)(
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


    def _remind_receipt(self) -> None:
        try:
            selected = selected_by_table(self._receipt_table, self._report_receipts, "receipt_id")
            if selected is None:
                ToastNotification.show_message("请先选择一条报告回执。", level="WARN", parent=self)
                return
            record = self._governance_callable("remind_ops_report_receipt", remind_ops_report_receipt)(
                _value(selected, "receipt_id"),
                project_root=self._project_root,
                note=self._investigation_note_edit.text().strip(),
            )
            self._refresh_page()
            self._detail_text.setPlainText(format_receipt_detail(record))
            ToastNotification.show_message("报告回执已催办。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"报告回执催办失败：{exc}", level="ERROR", parent=self)


    def _run_capacity_followups(self) -> None:
        try:
            records = self._governance_callable("run_ops_capacity_followups", run_ops_capacity_followups)(project_root=self._project_root, days=self._trend_days_spin.value())
            self._capacity_followups = self._governance_callable("list_ops_capacity_followups", list_ops_capacity_followups)(project_root=self._project_root, limit=20)
            self._fill_capacity_followups()
            lines = [
                "容量预测自动联动",
                f"本次生成联动建议：{len(records)} 条",
                *[f"- {_value(item, 'title')} | {_value(item, 'severity')} | {_value(item, 'summary')}" for item in records],
            ]
            self._detail_text.setPlainText("\n".join(lines))
            ToastNotification.show_message("容量联动建议已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"容量联动执行失败：{exc}", level="ERROR", parent=self)


    def _compare_asset_snapshots(self) -> None:
        try:
            record = self._governance_callable("compare_ops_asset_lifecycle_snapshots", compare_ops_asset_lifecycle_snapshots)(project_root=self._project_root)
            self._asset_diffs = self._governance_callable("list_ops_asset_lifecycle_diffs", list_ops_asset_lifecycle_diffs)(project_root=self._project_root, limit=20)
            self._fill_asset_diffs()
            self._last_open_path = _value(record, "markdown_path")
            self._detail_text.setPlainText(format_asset_diff_detail(record))
            ToastNotification.show_message("资产快照对比已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"资产快照对比失败：{exc}", level="ERROR", parent=self)


__all__ = ["OpsGovernanceRecoveryActionMixin"]
