#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Action handlers for OpsClosedLoopPage."""

from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.ops_closed_loop_page_common import page_attr as _page_attr


def _generate_correlation(self) -> None:
    report = _page_attr("build_model_data_runtime_correlation_report")(project_root=self._project_root)
    self._last_open_path = report.markdown_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"三方关联分析已生成：{report.verdict}", level="OK")

def _run_template(self) -> None:
    record = _page_attr("run_field_inspection_template")(
        str(self._template_combo.currentData() or "delivery"),
        project_root=self._project_root,
    )
    self._last_open_path = record.report_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"{record.template_name}已完成：{record.status}", level="OK")

def _classify_logs(self) -> None:
    report = _page_attr("classify_log_anomalies")(project_root=self._project_root)
    self._last_open_path = report.markdown_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"日志异常归类已完成，扫描 {report.total_lines} 行", level="OK")

def _create_diagnostic_package(self) -> None:
    package = _page_attr("create_offline_diagnostic_package")(project_root=self._project_root)
    self._last_open_path = package.zip_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"离线诊断包已生成：{package.zip_path}", level="OK")

def _create_sanitized_package(self) -> None:
    package = _page_attr("create_sanitized_diagnostic_package")(project_root=self._project_root)
    self._last_open_path = package.zip_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"脱敏诊断包已生成：脱敏 {package.redaction_count} 处", level="OK")

def _create_encrypted_package(self) -> None:
    package = _page_attr("create_encrypted_diagnostic_package")(project_root=self._project_root)
    self._last_open_path = package.protected_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"访问码诊断包已生成：访问码 {package.access_code}", level="OK")

def _create_professional_package(self) -> None:
    package = _page_attr("create_professional_encrypted_diagnostic_package")(project_root=self._project_root)
    self._last_open_path = package.protected_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"专业加密诊断包已生成：访问码 {package.access_code} | SHA256 {package.checksum_sha256[:8]}...",
        level="OK",
    )

def _run_storage_tiering(self) -> None:
    record = _page_attr("run_ops_center_storage_tiering")(project_root=self._project_root)
    self._last_open_path = record.markdown_path or record.archive_zip_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"冷热分层已执行：热层 {record.hot_file_total} 个，冷层 {record.cold_file_total} 个",
        level="OK",
    )

def _run_storage_cleanup(self) -> None:
    payload = _page_attr("run_ops_center_history_cleanup")(project_root=self._project_root)
    self._last_open_path = str(payload.get("markdown_path", "") or "")
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"历史清理已执行：清理 {len(payload.get('removed_paths', []) or [])} 项",
        level="OK",
    )

def _restore_latest_storage_layer(self) -> None:
    records = _page_attr("list_ops_center_storage_tiering_records")(project_root=self._project_root, limit=5)
    if not records:
        _page_attr("ToastNotification").show_message("暂无可恢复的冷热分层归档", level="INFO")
        return
    restored = _page_attr("restore_ops_center_archive_bundle")(records[0].tiering_id, project_root=self._project_root)
    self._last_open_path = restored.manifest_path or restored.restore_dir
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"已恢复最近归档层：{restored.restored_file_total} 个文件",
        level="OK",
    )

def _evaluate_release_observation(self) -> None:
    records = _page_attr("evaluate_model_release_observation_windows")(project_root=self._project_root)
    if records:
        self._last_open_path = records[0].report_path
        _page_attr("ToastNotification").show_message(f"上线观察窗口已评估：{len(records)} 条", level="OK")
    else:
        _page_attr("ToastNotification").show_message("暂无可评估的模型发布记录", level="INFO")
    self._refresh_records()

def _auto_evaluate_release_observation(self) -> None:
    records = _page_attr("run_due_model_release_observation_checks")(project_root=self._project_root)
    sla_events = _page_attr("run_remote_advice_sla_followups")(project_root=self._project_root)
    last_record_path = ""
    if records:
        last_record_path = records[0].report_path
    elif sla_events:
        last_record_path = sla_events[0].report_path
    if last_record_path:
        self._last_open_path = last_record_path
    if records or sla_events:
        self._status_lbl.setText(
            f"后台联动已执行：上线观察 {len(records)} 条，SLA 联动 {len(sla_events)} 条"
        )
        self._refresh_records()

def _prompt_text(self, title: str, label: str, default: str = "") -> tuple[str, bool]:
    value, ok = _page_attr("QInputDialog").getText(self, title, label, text=default)
    return str(value).strip(), bool(ok)

def _execute_rollback_approval(self) -> None:
    operator, ok = self._prompt_text("提交回滚审批", "请输入审批人名称：", "审批人A")
    if not ok:
        return
    note, ok = self._prompt_text("提交回滚审批", "请输入审批备注：", "同意按上线观察建议继续回滚流程。")
    if not ok:
        return
    try:
        approval = _page_attr("approve_model_rollback_approval")(
            config=self._config,
            project_root=self._project_root,
            operator=operator or "审批人",
            note=note,
        )
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"回滚审批执行失败：{exc}", level="WARN")
        return
    self._last_open_path = approval.report_path
    self._refresh_records()
    if approval.status == "已执行":
        message = f"回滚审批已执行：已切换到 {approval.rollback_target_model or '目标模型'}"
    else:
        progress = f"{len(getattr(approval, 'current_approvers', []) or [])}/{int(getattr(approval, 'required_approvers', 2) or 2)}"
        message = f"回滚审批已提交：当前进度 {progress}，状态 {approval.status}"
    _page_attr("ToastNotification").show_message(message, level="OK")

def _reject_rollback_approval(self) -> None:
    operator, ok = self._prompt_text("驳回回滚审批", "请输入驳回人名称：", "审批人B")
    if not ok:
        return
    reason, ok = self._prompt_text("驳回回滚审批", "请输入驳回原因：", "结合现场情况决定暂不回滚。")
    if not ok:
        return
    try:
        approval = _page_attr("reject_model_rollback_approval")(
            project_root=self._project_root,
            operator=operator or "审批人",
            reason=reason,
        )
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"驳回回滚审批失败：{exc}", level="WARN")
        return
    self._last_open_path = approval.report_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"回滚审批已驳回：{approval.rejection_reason}", level="OK")

def _export_rollback_audit(self) -> None:
    report = _page_attr("export_model_rollback_audit_report")(project_root=self._project_root)
    self._last_open_path = report.markdown_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"回滚审批审计已导出：{report.approval_count} 条", level="OK")

def _assess_release_risk(self) -> None:
    record = _page_attr("assess_model_release_risk")(project_root=self._project_root)
    self._last_open_path = record.report_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"模型发布风险评分已生成：{record.risk_level}风险 {record.risk_score:.1f}", level="WARN" if record.risk_level == "高" else "OK")

def _import_remote_advice(self) -> None:
    file_path, _ = _page_attr("QFileDialog").getOpenFileName(
        self,
        "选择远程协助建议包",
        "",
        "建议包 (*.zip *.json *.md *.txt);;所有文件 (*)",
    )
    if not file_path:
        return
    record = _page_attr("import_remote_assistance_advice")(file_path, project_root=self._project_root)
    self._last_open_path = record.report_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"远程协助建议已导入：{record.suggestion_count} 条，责任人 {getattr(record, 'suggested_assignee', '') or '现场负责人'}",
        level="OK",
    )

def _map_remote_advice_to_template(self) -> None:
    try:
        record = _page_attr("map_remote_advice_to_ticket_template")(project_root=self._project_root)
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"建议映射工单模板失败：{exc}", level="WARN")
        return
    self._last_open_path = record.report_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(
        f"已映射工单模板：{record.ticket_template_name or '远程诊断处置模板'} / SLA {record.sla_hours} 小时",
        level="OK",
    )

def _convert_remote_advice_to_tickets(self) -> None:
    tickets = _page_attr("create_tickets_from_remote_advice")(project_root=self._project_root)
    self._refresh_records()
    if tickets:
        _page_attr("ToastNotification").show_message(f"远程建议已转工单：{len(tickets)} 个", level="OK")
    else:
        _page_attr("ToastNotification").show_message("暂无可转工单的远程建议", level="INFO")

def _run_sla_followups(self) -> None:
    events = _page_attr("run_remote_advice_sla_followups")(project_root=self._project_root)
    if events:
        self._last_open_path = events[0].report_path
        _page_attr("ToastNotification").show_message(f"SLA 联动已执行：{len(events)} 条", level="OK")
    else:
        _page_attr("ToastNotification").show_message("当前没有需要提醒、催办或升级的工单", level="INFO")
    self._refresh_records()

def _refresh_multi_site_overview(self) -> None:
    records = _page_attr("build_multi_site_ops_overview")(project_root=self._project_root)
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"多站点运维总览已刷新：{len(records)} 个站点", level="OK")

def _generate_duty_report(self) -> None:
    report = _page_attr("generate_production_duty_daily_report")(project_root=self._project_root)
    self._last_open_path = report.markdown_path
    self._refresh_records()
    _page_attr("ToastNotification").show_message(f"生产值班日报已生成：{report.report_date}", level="OK")

def _open_last_file(self) -> None:
    if not self._last_open_path:
        _page_attr("ToastNotification").show_message("暂无可打开文件，请先生成报告或诊断包", level="WARN")
        return
    path = Path(self._last_open_path)
    if not path.exists():
        _page_attr("ToastNotification").show_message(f"文件不存在：{path}", level="WARN")
        return
    if _page_attr("QDesktopServices").openUrl(_page_attr("QUrl").fromLocalFile(str(path))):
        _page_attr("ToastNotification").show_message("已打开最近生成文件", level="OK")
    else:
        _page_attr("ToastNotification").show_message("打开文件失败，请检查系统默认程序或文件权限", level="WARN")


_ACTION_METHODS = (
    "_generate_correlation",
    "_run_template",
    "_classify_logs",
    "_create_diagnostic_package",
    "_create_sanitized_package",
    "_create_encrypted_package",
    "_create_professional_package",
    "_run_storage_tiering",
    "_run_storage_cleanup",
    "_restore_latest_storage_layer",
    "_evaluate_release_observation",
    "_auto_evaluate_release_observation",
    "_prompt_text",
    "_execute_rollback_approval",
    "_reject_rollback_approval",
    "_export_rollback_audit",
    "_assess_release_risk",
    "_import_remote_advice",
    "_map_remote_advice_to_template",
    "_convert_remote_advice_to_tickets",
    "_run_sla_followups",
    "_refresh_multi_site_overview",
    "_generate_duty_report",
    "_open_last_file",
)


def install_ops_closed_loop_page_actions(page_cls) -> None:
    for name in _ACTION_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_ops_closed_loop_page_actions"]
