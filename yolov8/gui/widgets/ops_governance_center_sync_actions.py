"""Sync, search, report, and inspection actions for the governance center."""

from __future__ import annotations

from yolov8.gui.widgets.ops_governance_center_action_base import OpsGovernanceCallableMixin
from yolov8.gui.widgets.ops_governance_center_action_deps import (
    _value,
    format_inspection_detail,
    format_health_detail,
    ToastNotification,
    analyze_ops_ledger_index_health,
    apply_ops_search_template,
    export_ops_center_search_results,
    export_ops_governance_report,
    generate_ops_config_approval_sla_reminders,
    get_ops_ledger_auto_sync_state,
    repair_ops_ledger_index_health,
    run_due_ops_governance_inspection,
    run_due_ops_ledger_auto_sync,
    run_ops_center_monthly_compression,
    run_ops_governance_inspection_once,
    run_ops_ledger_incremental_sync,
    save_ops_governance_inspection_schedule,
    save_ops_search_template,
    search_ops_center_ledger,
    set_ops_ledger_auto_sync_state,
)


class OpsGovernanceSyncActionMixin(OpsGovernanceCallableMixin):
    """Sync, search, report, and inspection actions for the governance center."""

    def _run_startup_auto_sync(self) -> None:
        try:
            state = self._governance_callable("get_ops_ledger_auto_sync_state", get_ops_ledger_auto_sync_state)(project_root=self._project_root)
            if not _value(state, "enabled", True):
                return
            snapshot = self._governance_callable("run_ops_ledger_incremental_sync", run_ops_ledger_incremental_sync)(project_root=self._project_root, reason="GUI 启动")
            self._last_open_path = snapshot.markdown_path
        except Exception as exc:
            self._status_lbl.setText(f"GUI 启动自动同步失败：{exc}")


    def _run_due_auto_sync(self) -> None:
        try:
            state = self._governance_callable("run_due_ops_ledger_auto_sync", run_due_ops_ledger_auto_sync)(project_root=self._project_root, reason="GUI 定时任务")
            inspection = self._governance_callable("run_due_ops_governance_inspection", run_due_ops_governance_inspection)(project_root=self._project_root, reason="GUI 定时治理巡检")
            if _value(state, "last_status"):
                self._status_lbl.setText(_value(state, "last_status"))
            if inspection is not None:
                self._status_lbl.setText(f"治理日报已自动投递：{_value(inspection, 'risk_level')}")
            self._refresh_page()
        except Exception as exc:
            self._status_lbl.setText(f"自动增量同步失败：{exc}")


    def _save_auto_sync_state(self) -> None:
        try:
            state = self._governance_callable("set_ops_ledger_auto_sync_state", set_ops_ledger_auto_sync_state)(
                project_root=self._project_root,
                enabled=self._auto_sync_check.isChecked(),
                interval_minutes=self._auto_sync_minutes.value(),
                last_status="自动增量同步策略已保存。",
            )
            self._status_lbl.setText(f"自动同步：{'启用' if _value(state, 'enabled') else '停用'}，周期 {_value(state, 'interval_minutes')} 分钟。")
            ToastNotification.show_message("自动增量同步策略已保存。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"自动同步策略保存失败：{exc}", level="ERROR", parent=self)


    def _sync_ledger(self) -> None:
        try:
            snapshot = self._governance_callable("run_ops_ledger_incremental_sync", run_ops_ledger_incremental_sync)(project_root=self._project_root, reason="手动同步")
            self._last_open_path = snapshot.markdown_path
            self._ledger_lbl.setText(f"SQLite 台账：{snapshot.record_count} 条记录，{snapshot.indexed_modules} 个模块，路径 {snapshot.db_path}")
            self._refresh_page()
            self._status_lbl.setText("SQLite 台账增量同步完成。")
            ToastNotification.show_message("SQLite 台账增量同步完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"SQLite 台账同步失败：{exc}", level="ERROR", parent=self)


    def _run_search(self) -> None:
        try:
            module = str(self._module_filter_combo.currentData() or "")
            self._search_results = self._governance_callable("search_ops_center_ledger", search_ops_center_ledger)(
                self._search_edit.text().strip(),
                project_root=self._project_root,
                modules=[module] if module else None,
                status=self._status_filter_edit.text().strip(),
                site=self._site_filter_edit.text().strip(),
                camera=self._camera_filter_edit.text().strip(),
                risk_level=str(self._risk_filter_combo.currentData() or ""),
                start_at=self._start_time_edit.text().strip(),
                end_at=self._end_time_edit.text().strip(),
                limit=80,
            )
            self._fill_search_results()
            self._status_lbl.setText(f"全局搜索完成：{len(self._search_results)} 条结果。")
        except Exception as exc:
            ToastNotification.show_message(f"全局搜索失败：{exc}", level="ERROR", parent=self)


    def _current_search_filters(self) -> dict:
        module = str(self._module_filter_combo.currentData() or "")
        return {
            "modules": [module] if module else [],
            "status": self._status_filter_edit.text().strip(),
            "site": self._site_filter_edit.text().strip(),
            "camera": self._camera_filter_edit.text().strip(),
            "risk_level": str(self._risk_filter_combo.currentData() or ""),
            "start_at": self._start_time_edit.text().strip(),
            "end_at": self._end_time_edit.text().strip(),
        }


    def _export_search_results(self) -> None:
        try:
            filters = self._current_search_filters()
            record = self._governance_callable("export_ops_center_search_results", export_ops_center_search_results)(
                self._search_edit.text().strip(),
                project_root=self._project_root,
                modules=filters["modules"] or None,
                status=filters["status"],
                site=filters["site"],
                camera=filters["camera"],
                risk_level=filters["risk_level"],
                start_at=filters["start_at"],
                end_at=filters["end_at"],
                results=self._search_results or None,
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            ToastNotification.show_message(f"搜索结果已导出：{record.result_count} 条。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"搜索结果导出失败：{exc}", level="ERROR", parent=self)


    def _save_search_template(self) -> None:
        try:
            keyword = self._search_edit.text().strip()
            filters = self._current_search_filters()
            label_parts = [keyword or "全部记录"]
            if filters["modules"]:
                label_parts.append(filters["modules"][0])
            if filters["status"]:
                label_parts.append(filters["status"])
            name = " / ".join(label_parts)
            record = self._governance_callable("save_ops_search_template", save_ops_search_template)(
                name,
                project_root=self._project_root,
                query=keyword,
                filters=filters,
                group_name=self._template_group_edit.text().strip() or "默认分组",
                site_group=self._template_site_group_edit.text().strip() or "全部站点",
                risk_level=str(self._risk_filter_combo.currentData() or "全部风险") or "全部风险",
                scenario=str(self._template_scenario_combo.currentData() or "通用场景"),
                shared=self._template_shared_check.isChecked(),
                tags=[part for part in [filters["status"], filters["risk_level"], filters["site"]] if part],
                note="由运维治理中心保存。",
            )
            self._refresh_page()
            index = self._template_combo.findData(record.template_id)
            if index >= 0:
                self._template_combo.setCurrentIndex(index)
            ToastNotification.show_message("搜索模板已保存。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"搜索模板保存失败：{exc}", level="ERROR", parent=self)


    def _apply_search_template(self) -> None:
        template_id = str(self._template_combo.currentData() or "")
        if not template_id:
            ToastNotification.show_message("请先选择一个搜索模板。", level="WARN", parent=self)
            return
        try:
            template, results = self._governance_callable("apply_ops_search_template", apply_ops_search_template)(template_id, project_root=self._project_root)
            filters = dict(_value(template, "filters", {}) or {})
            self._search_edit.setText(_value(template, "query", ""))
            module = (filters.get("modules") or [""])[0] if isinstance(filters.get("modules"), list) else str(filters.get("modules", "") or "")
            module_index = self._module_filter_combo.findData(module)
            self._module_filter_combo.setCurrentIndex(module_index if module_index >= 0 else 0)
            self._status_filter_edit.setText(str(filters.get("status", "") or ""))
            self._site_filter_edit.setText(str(filters.get("site", "") or ""))
            self._camera_filter_edit.setText(str(filters.get("camera", "") or ""))
            risk_index = self._risk_filter_combo.findData(str(filters.get("risk_level", "") or ""))
            self._risk_filter_combo.setCurrentIndex(risk_index if risk_index >= 0 else 0)
            self._start_time_edit.setText(str(filters.get("start_at", "") or ""))
            self._end_time_edit.setText(str(filters.get("end_at", "") or ""))
            self._search_results = results
            self._fill_search_results()
            self._status_lbl.setText(f"已套用搜索模板：{template.name}，命中 {len(results)} 条。")
        except Exception as exc:
            ToastNotification.show_message(f"搜索模板套用失败：{exc}", level="ERROR", parent=self)


    def _export_governance_report(self) -> None:
        try:
            bundle = self._governance_callable("export_ops_governance_report", export_ops_governance_report)(project_root=self._project_root)
            self._last_open_path = bundle.markdown_path
            self._refresh_page()
            ToastNotification.show_message("运维治理报告已导出。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"运维治理报告导出失败：{exc}", level="ERROR", parent=self)


    def _run_monthly_compression(self) -> None:
        try:
            record = self._governance_callable("run_ops_center_monthly_compression", run_ops_center_monthly_compression)(project_root=self._project_root, retention_days=30)
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(
                "\n".join(["长期运行数据压缩", f"摘要：{record.summary}", f"归档目录：{record.archive_dir}", f"压缩包：{record.archive_zip_path or '-'}"])
            )
            ToastNotification.show_message("长期运行数据压缩已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"长期运行数据压缩失败：{exc}", level="ERROR", parent=self)


    def _save_governance_inspection_schedule(self) -> None:
        try:
            state = self._governance_callable("save_ops_governance_inspection_schedule", save_ops_governance_inspection_schedule)(
                project_root=self._project_root,
                enabled=self._inspection_check.isChecked(),
                interval_hours=self._inspection_hours.value(),
                deliver_to_inbox=True,
                site_scope=self._template_site_group_edit.text().strip() or "全部站点",
                note="由运维治理中心保存。",
            )
            self._status_lbl.setText(
                f"治理日报投递计划已保存：{'启用' if _value(state, 'enabled') else '停用'}，周期 {_value(state, 'interval_hours')} 小时。"
            )
            ToastNotification.show_message("治理日报投递计划已保存。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"治理日报投递计划保存失败：{exc}", level="ERROR", parent=self)


    def _run_governance_inspection(self) -> None:
        try:
            record = self._governance_callable("run_ops_governance_inspection_once", run_ops_governance_inspection_once)(
                project_root=self._project_root,
                schedule_id="manual",
                deliver_to_inbox=True,
                reason="手动治理巡检",
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_inspection_detail(record))
            ToastNotification.show_message("治理巡检日报已生成并投递到消息中心。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"治理巡检日报生成失败：{exc}", level="ERROR", parent=self)


    def _analyze_ledger_health(self) -> None:
        try:
            record = self._governance_callable("analyze_ops_ledger_index_health", analyze_ops_ledger_index_health)(project_root=self._project_root)
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_health_detail(record))
            ToastNotification.show_message("SQLite 索引健康分析已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"SQLite 索引健康分析失败：{exc}", level="ERROR", parent=self)


    def _repair_ledger_health(self) -> None:
        try:
            record = self._governance_callable("repair_ops_ledger_index_health", repair_ops_ledger_index_health)(project_root=self._project_root, note="由运维治理中心触发。")
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(
                "\n".join(
                    [
                        "SQLite 索引自修复",
                        f"状态：{_value(record, 'status')}",
                        f"摘要：{_value(record, 'summary')}",
                        f"报告：{_value(record, 'markdown_path')}",
                    ]
                )
            )
            ToastNotification.show_message("SQLite 索引自修复已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"SQLite 索引自修复失败：{exc}", level="ERROR", parent=self)


    def _refresh_sla_reminders(self) -> None:
        try:
            reminders = self._governance_callable("generate_ops_config_approval_sla_reminders", generate_ops_config_approval_sla_reminders)(project_root=self._project_root)
            self._refresh_page()
            self._detail_text.setPlainText(f"审批 SLA 提醒已刷新：{len(reminders)} 条。")
            ToastNotification.show_message("审批 SLA 提醒已刷新。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批 SLA 提醒刷新失败：{exc}", level="ERROR", parent=self)


__all__ = ["OpsGovernanceSyncActionMixin"]
