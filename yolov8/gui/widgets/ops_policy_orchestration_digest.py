"""Digest delivery helpers for the ops policy orchestration page."""

from __future__ import annotations

import sys
from typing import Callable

from yolov8.gui.widgets.ops_policy_orchestration_details import (
    format_digest_delivery_scope,
    format_digest_message_types,
    value as _value,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    generate_ops_policy_hit_digest_report,
    list_ops_policy_digest_delivery_templates,
    run_due_ops_policy_digest_schedules,
    save_ops_policy_digest_delivery_template,
    save_ops_policy_digest_schedule,
)


class OpsPolicyDigestMixin:
    """Digest delivery templates, digest schedules, and digest report actions."""

    def _digest_callable(self, name: str, fallback: Callable) -> Callable:
        module = sys.modules.get(self.__class__.__module__)
        return getattr(module, name, fallback)

    def _digest_list_delivery_templates(self) -> Callable:
        return self._digest_callable("list_ops_policy_digest_delivery_templates", list_ops_policy_digest_delivery_templates)

    def _digest_save_delivery_template(self) -> Callable:
        return self._digest_callable("save_ops_policy_digest_delivery_template", save_ops_policy_digest_delivery_template)

    def _digest_save_schedule(self) -> Callable:
        return self._digest_callable("save_ops_policy_digest_schedule", save_ops_policy_digest_schedule)

    def _digest_run_due_schedules(self) -> Callable:
        return self._digest_callable("run_due_ops_policy_digest_schedules", run_due_ops_policy_digest_schedules)

    def _digest_generate_report(self) -> Callable:
        return self._digest_callable("generate_ops_policy_hit_digest_report", generate_ops_policy_hit_digest_report)

    def _selected_digest_template(self):
        template_id = str(self._digest_template_combo.currentData() or "").strip()
        if not template_id:
            return None
        return next((item for item in self._digest_templates if _value(item, "template_id", "") == template_id), None)


    def _selected_digest_template_id(self) -> str:
        return str(self._digest_template_combo.currentData() or "").strip()


    def _selected_digest_delivery_scope(self) -> str:
        return str(self._digest_delivery_scope_combo.currentData() or "all")


    def _selected_digest_delivery_site_group(self) -> str:
        if self._selected_digest_delivery_scope() != "site_group":
            return ""
        return self._digest_delivery_sites_edit.text().strip()


    def _selected_digest_delivery_site_ids(self) -> list[str]:
        if self._selected_digest_delivery_scope() != "selected":
            return []
        return self._split_editor_values(self._digest_delivery_sites_edit.text())


    def _selected_digest_message_types(self) -> list[str]:
        message_types = []
        if self._digest_message_overview_check.isChecked():
            message_types.append("overview")
        if self._digest_message_high_risk_check.isChecked():
            message_types.append("high_risk")
        if self._digest_message_benefit_check.isChecked():
            message_types.append("benefit")
        return message_types or ["overview"]


    def _sync_digest_delivery_controls(self, _checked=None) -> None:
        auto_deliver = self._digest_schedule_auto_deliver_check.isChecked()
        scoped = self._selected_digest_delivery_scope() in {"selected", "site_group"}
        self._digest_template_combo.setEnabled(auto_deliver)
        self._digest_template_name_edit.setEnabled(auto_deliver)
        self._digest_delivery_scope_combo.setEnabled(auto_deliver)
        self._digest_delivery_sites_edit.setEnabled(auto_deliver and scoped)
        self._digest_message_overview_check.setEnabled(auto_deliver)
        self._digest_message_high_risk_check.setEnabled(auto_deliver)
        self._digest_message_benefit_check.setEnabled(auto_deliver)


    def _refresh_digest_template_combo(self, selected_id: str = "") -> None:
        current_id = selected_id or self._selected_digest_template_id()
        self._digest_template_combo.blockSignals(True)
        try:
            self._digest_template_combo.clear()
            self._digest_template_combo.addItem("不使用模板", "")
            for template in self._digest_templates:
                scope = format_digest_delivery_scope(template)
                message_types = format_digest_message_types(template)
                label = f"{_value(template, 'name', '未命名模板')}（{scope} / {message_types}）"
                self._digest_template_combo.addItem(label, _value(template, "template_id", ""))
            index = self._digest_template_combo.findData(current_id)
            self._digest_template_combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self._digest_template_combo.blockSignals(False)


    def _set_digest_delivery_scope(self, scope: str) -> None:
        index = self._digest_delivery_scope_combo.findData(scope)
        self._digest_delivery_scope_combo.setCurrentIndex(index if index >= 0 else 0)


    def _apply_digest_template_record(self, template) -> None:
        if template is None:
            return
        scope = str(_value(template, "delivery_scope", "all") or "all")
        self._set_digest_delivery_scope(scope)
        if scope == "site_group":
            self._digest_delivery_sites_edit.setText(str(_value(template, "site_group", "") or ""))
        elif scope == "selected":
            site_ids = [str(item).strip() for item in list(_value(template, "delivery_site_ids", []) or []) if str(item).strip()]
            self._digest_delivery_sites_edit.setText("、".join(site_ids))
        else:
            self._digest_delivery_sites_edit.clear()
        message_types = {str(item).strip() for item in list(_value(template, "delivery_message_types", []) or []) if str(item).strip()}
        self._digest_message_overview_check.setChecked("overview" in message_types)
        self._digest_message_high_risk_check.setChecked("high_risk" in message_types)
        self._digest_message_benefit_check.setChecked("benefit" in message_types)
        if not message_types:
            self._digest_message_overview_check.setChecked(True)
        self._digest_template_name_edit.setText(str(_value(template, "name", "") or ""))
        self._sync_digest_delivery_controls()


    def _apply_digest_template_from_combo(self, _index: int = 0) -> None:
        if self._loading_editor:
            return
        self._apply_digest_template_record(self._selected_digest_template())


    def _load_digest_schedule_editor(self, record) -> None:
        if record is None:
            return
        self._loading_editor = True
        self._digest_schedule_enabled_check.setChecked(bool(_value(record, "enabled", True)))
        self._digest_schedule_auto_deliver_check.setChecked(bool(_value(record, "auto_deliver", True)))
        period = str(_value(record, "period_type", "daily") or "daily")
        index = self._digest_period_combo.findData(period)
        self._digest_period_combo.setCurrentIndex(index if index >= 0 else 0)
        weekday = int(_value(record, "weekday", 0) or 0)
        self._digest_weekday_combo.setCurrentIndex(max(0, min(weekday, self._digest_weekday_combo.count() - 1)))
        self._digest_hour_spin.setValue(int(_value(record, "hour", 9) or 9))
        self._digest_minute_spin.setValue(int(_value(record, "minute", 0) or 0))
        template_id = str(_value(record, "delivery_template_id", "") or "")
        self._digest_template_combo.setCurrentIndex(
            self._digest_template_combo.findData(template_id) if self._digest_template_combo.findData(template_id) >= 0 else 0
        )
        self._digest_template_name_edit.setText(str(_value(record, "delivery_template_name", "") or ""))
        site_group = str(_value(record, "delivery_site_group", "") or "").strip()
        site_ids = [str(item).strip() for item in list(_value(record, "delivery_site_ids", []) or []) if str(item).strip()]
        if site_group:
            self._set_digest_delivery_scope("site_group")
            self._digest_delivery_sites_edit.setText(site_group)
        else:
            self._set_digest_delivery_scope("selected" if site_ids else "all")
            self._digest_delivery_sites_edit.setText("、".join(site_ids))
        message_types = {str(item).strip() for item in list(_value(record, "delivery_message_types", []) or []) if str(item).strip()}
        self._digest_message_overview_check.setChecked("overview" in message_types or not message_types)
        self._digest_message_high_risk_check.setChecked("high_risk" in message_types)
        self._digest_message_benefit_check.setChecked("benefit" in message_types)
        self._sync_digest_delivery_controls()
        self._loading_editor = False


    def _save_digest_delivery_template(self) -> None:
        scope = self._selected_digest_delivery_scope()
        message_types = self._selected_digest_message_types()
        default_name = {
            "all": "全部站点投递模板",
            "site_group": f"{self._selected_digest_delivery_site_group() or '站点组'}投递模板",
            "selected": "指定站点投递模板",
        }.get(scope, "投递模板")
        template = self._digest_save_delivery_template()(
            project_root=self._project_root,
            name=self._digest_template_name_edit.text().strip() or default_name,
            delivery_scope=scope,
            site_group=self._selected_digest_delivery_site_group(),
            delivery_site_ids=self._selected_digest_delivery_site_ids(),
            delivery_message_types=message_types,
            note="GUI 保存的策略日报/周报自动投递模板",
        )
        self._digest_templates = list(self._digest_list_delivery_templates()(project_root=self._project_root))
        self._refresh_digest_template_combo(str(_value(template, "template_id", "")))
        self._apply_digest_template_record(template)
        ToastNotification.show_message(f"投递模板已保存：{template.name}。", level="OK")


    def _save_digest_schedule(self) -> None:
        record = self._digest_save_schedule()(
            project_root=self._project_root,
            period_type=str(self._digest_period_combo.currentData() or "daily"),
            weekday=int(self._digest_weekday_combo.currentData() or 0),
            hour=self._digest_hour_spin.value(),
            minute=self._digest_minute_spin.value(),
            enabled=self._digest_schedule_enabled_check.isChecked(),
            auto_deliver=self._digest_schedule_auto_deliver_check.isChecked(),
            delivery_template_id=self._selected_digest_template_id(),
            delivery_site_group=self._selected_digest_delivery_site_group(),
            delivery_site_ids=self._selected_digest_delivery_site_ids(),
            delivery_message_types=self._selected_digest_message_types(),
            note="GUI 保存的策略日报/周报自动排程",
        )
        self._refresh_page()
        if self._digest_schedule_table.rowCount():
            self._active_detail_source = "digest_schedule"
            self._digest_schedule_table.selectRow(0)
            self._refresh_detail()
        label = "日报" if str(record.period_type or "") == "daily" else "周报"
        ToastNotification.show_message(f"策略{label}自动排程已保存。", level="OK")


    def _run_due_digest_schedules(self) -> None:
        records = self._digest_run_due_schedules()(project_root=self._project_root)
        self._refresh_page()
        if records:
            self._active_detail_source = "digest"
            self._digest_table.selectRow(0)
            self._refresh_detail()
        delivered = sum(int(_value(item, "delivered_message_count", 0) or 0) for item in records)
        ToastNotification.show_message(
            f"策略报告排程执行完成：生成 {len(records)} 份，投递消息中心 {delivered} 条。",
            level="OK" if records else "WARN",
        )


    def _generate_policy_digest(self, period_type: str) -> None:
        record = self._digest_generate_report()(project_root=self._project_root, period_type=period_type)
        self._last_open_path = str(_value(record, "markdown_path", "") or self._last_open_path)
        self._refresh_page()
        self._active_detail_source = "digest"
        self._digest_table.selectRow(0)
        self._refresh_detail()
        label = "日报" if period_type == "daily" else "周报"
        ToastNotification.show_message(f"策略命中{label}已生成：{_value(record, 'total_runs', 0)} 次命中。", level="OK")


__all__ = ["OpsPolicyDigestMixin"]

