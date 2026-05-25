"""Config-change, quick-fix, release review, and backup actions for the governance center."""

from __future__ import annotations

from yolov8.gui.widgets.ops_governance_center_action_base import OpsGovernanceCallableMixin
from yolov8.gui.widgets.ops_governance_center_action_deps import (
    _value,
    format_impact_detail,
    format_approval_detail,
    format_fix_run_detail,
    format_action_record_detail,
    format_review_detail,
    selected_action,
    selected_by_table,
    ToastNotification,
    approve_ops_config_change_approval,
    backup_ops_ledger_module,
    build_model_release_effect_review_v2,
    create_ops_config_change_approval_from_impact,
    estimate_ops_config_change_impact,
    execute_ops_quick_fix_action,
    preview_ops_quick_fix_action,
    reject_ops_config_change_approval,
    run_ops_quick_fix_center,
)


class OpsGovernanceChangeActionMixin(OpsGovernanceCallableMixin):
    """Config-change, quick-fix, release review, and backup actions for the governance center."""

    def _run_impact(self) -> None:
        try:
            report = self._governance_callable("estimate_ops_config_change_impact", estimate_ops_config_change_impact)(
                project_root=self._project_root,
                change_type=str(self._change_combo.currentData() or ""),
                target=self._target_edit.text().strip(),
            )
            self._last_open_path = report.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_impact_detail(report))
            ToastNotification.show_message("配置变更影响预估已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"影响预估失败：{exc}", level="ERROR", parent=self)


    def _create_approval_from_selected_impact(self) -> None:
        try:
            item = selected_by_table(self._impact_table, self._impact_reports, "report_id")
            if item is None:
                item = self._governance_callable("estimate_ops_config_change_impact", estimate_ops_config_change_impact)(
                    project_root=self._project_root,
                    change_type=str(self._change_combo.currentData() or ""),
                    target=self._target_edit.text().strip(),
                )
            record = self._governance_callable("create_ops_config_change_approval_from_impact", create_ops_config_change_approval_from_impact)(
                _value(item, "report_id"),
                project_root=self._project_root,
                note="由运维治理中心生成审批预演单。",
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_approval_detail(record))
            ToastNotification.show_message("配置变更审批单已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批单生成失败：{exc}", level="ERROR", parent=self)


    def _approve_selected_change(self) -> None:
        try:
            item = selected_by_table(self._approval_table, self._approval_records, "approval_id")
            if item is None:
                ToastNotification.show_message("请先选择一条审批单。", level="WARN", parent=self)
                return
            record = self._governance_callable("approve_ops_config_change_approval", approve_ops_config_change_approval)(
                _value(item, "approval_id"),
                project_root=self._project_root,
                operator="GUI",
                note="用户在运维治理中心确认审批。",
                execute=True,
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_approval_detail(record))
            ToastNotification.show_message("审批已通过，并已记录执行后复盘。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批执行失败：{exc}", level="ERROR", parent=self)


    def _reject_selected_change(self) -> None:
        try:
            item = selected_by_table(self._approval_table, self._approval_records, "approval_id")
            if item is None:
                ToastNotification.show_message("请先选择一条审批单。", level="WARN", parent=self)
                return
            record = self._governance_callable("reject_ops_config_change_approval", reject_ops_config_change_approval)(
                _value(item, "approval_id"),
                project_root=self._project_root,
                operator="GUI",
                reason="用户在运维治理中心驳回。",
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_approval_detail(record))
            ToastNotification.show_message("审批单已驳回。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批驳回失败：{exc}", level="ERROR", parent=self)


    def _run_quick_fix(self) -> None:
        try:
            record = self._governance_callable("run_ops_quick_fix_center", run_ops_quick_fix_center)(
                project_root=self._project_root,
                auto_fix=self._auto_fix_check.isChecked(),
            )
            self._last_open_path = record.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_fix_run_detail(record))
            ToastNotification.show_message("快速修复扫描已完成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"快速修复扫描失败：{exc}", level="ERROR", parent=self)


    def _preview_selected_fix_action(self) -> None:
        try:
            item = selected_action(self._action_table, self._quick_fix_actions)
            if item is None:
                ToastNotification.show_message("请先选择一条修复动作。", level="WARN", parent=self)
                return
            preview = self._governance_callable("preview_ops_quick_fix_action", preview_ops_quick_fix_action)(
                _value(item, "action_key"),
                project_root=self._project_root,
                issue_id=_value(item, "issue_id"),
            )
            self._last_open_path = preview.markdown_path
            self._detail_text.setPlainText(
                "\n".join(
                    [
                        "快速修复动作执行前预览",
                        f"动作：{preview.title}",
                        f"摘要：{preview.summary}",
                        f"需确认：{'是' if preview.requires_confirmation else '否'}",
                        "影响对象：",
                        *[f"- {_value(row, '类型')} | {_value(row, '对象')} | {_value(row, '影响')}" for row in preview.impacted_items],
                        "风险提醒：",
                        *[f"- {text}" for text in (preview.warnings or ["未发现额外风险提醒。"])],
                    ]
                )
            )
            ToastNotification.show_message("修复动作预览已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"修复动作预览失败：{exc}", level="ERROR", parent=self)


    def _execute_selected_fix_action(self) -> None:
        try:
            item = selected_action(self._action_table, self._quick_fix_actions)
            if item is None:
                ToastNotification.show_message("请先选择一条修复动作。", level="WARN", parent=self)
                return
            record = self._governance_callable("execute_ops_quick_fix_action", execute_ops_quick_fix_action)(
                _value(item, "action_key"),
                project_root=self._project_root,
                issue_id=_value(item, "issue_id"),
                confirmed=self._confirm_action_check.isChecked(),
                note="由运维治理中心执行。",
            )
            self._last_open_path = _value(record, "report_path", "")
            self._refresh_page()
            self._detail_text.setPlainText(format_action_record_detail(record))
            ToastNotification.show_message(f"修复动作结果：{record.status}", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"修复动作执行失败：{exc}", level="ERROR", parent=self)


    def _run_release_review(self) -> None:
        try:
            report = self._governance_callable("build_model_release_effect_review_v2", build_model_release_effect_review_v2)(project_root=self._project_root)
            self._last_open_path = report.markdown_path
            self._refresh_page()
            self._detail_text.setPlainText(format_review_detail(report))
            ToastNotification.show_message("上线效果复盘二期已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"上线复盘生成失败：{exc}", level="ERROR", parent=self)


    def _backup_selected_module(self) -> None:
        try:
            record = self._governance_callable("backup_ops_ledger_module", backup_ops_ledger_module)(str(self._backup_module_combo.currentData() or "全部"), project_root=self._project_root)
            self._last_open_path = record.backup_zip_path or record.manifest_path
            self._status_lbl.setText(record.summary)
            ToastNotification.show_message("模块备份已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"模块备份失败：{exc}", level="ERROR", parent=self)


__all__ = ["OpsGovernanceChangeActionMixin"]
