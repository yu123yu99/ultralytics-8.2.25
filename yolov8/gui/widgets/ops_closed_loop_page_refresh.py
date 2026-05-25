#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Refresh and record rendering helpers for OpsClosedLoopPage."""

from __future__ import annotations

from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.ops_closed_loop_page_common import page_attr as _page_attr


def apply_navigation_context(self, context: dict | None) -> None:
    self._navigation_context = dict(context or {})
    self._refresh_records()

def _refresh_support_panel(self) -> None:
    profile = _page_attr("build_model_profile")(
        self._config.get_model_path("yolov8/weights/yolov8n.pt"),
        config=self._config,
    )
    _page_attr("populate_yolo_support_panel")(
        getattr(self, "_support_table", None),
        getattr(self, "_support_summary_lbl", None),
        config=self._config,
        current_profile=profile,
        summary_prefix="å½åè¿ç»´é­ç¯é¾å·²çº³å¥",
    )

def _select_record_from_navigation_context(self) -> bool:
    context = self._navigation_context
    if not context or not self._timeline_records:
        return False
    best_index = -1
    best_score = 0
    targets = {
        "event_id": str(context.get("event_id", "") or ""),
        "ticket_id": str(context.get("ticket_id", "") or context.get("converted_ticket_id", "") or ""),
        "site_name": str(context.get("site_name", "") or ""),
        "site_id": str(context.get("site_id", "") or ""),
        "camera_label": str(context.get("camera_label", "") or ""),
        "source_label": str(context.get("source_label", "") or ""),
    }
    for index, record in enumerate(self._timeline_records):
        haystack = " | ".join([record.event_id, record.title, record.summary, record.reference]).lower()
        score = 0
        if targets["event_id"] and record.event_id == targets["event_id"]:
            score = max(score, 160)
        if targets["ticket_id"]:
            ticket = targets["ticket_id"].lower()
            if record.reference.lower() == ticket or record.event_id.lower() == ticket:
                score = max(score, 140)
            elif ticket in haystack:
                score = max(score, 110)
        for key, bonus in (("site_name", 90), ("site_id", 70), ("camera_label", 70), ("source_label", 60)):
            text = targets[key].lower()
            if text and text in haystack:
                score = max(score, bonus)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index < 0 or best_score <= 0:
        return False
    self._record_table.selectRow(best_index)
    matched = self._timeline_records[best_index]
    self._status_lbl.setText(f"已根据深链上下文定位到记录：{matched.event_type} / {matched.title}")
    return True

def _refresh_records(self) -> None:
    guard_events = _page_attr("list_runtime_guard_alert_events")(project_root=self._project_root, limit=20)
    correlations = _page_attr("list_ops_correlation_reports")(project_root=self._project_root, limit=20)
    inspections = _page_attr("list_field_inspection_tasks")(project_root=self._project_root, limit=20)
    log_reports = _page_attr("list_log_anomaly_reports")(project_root=self._project_root, limit=20)
    packages = _page_attr("list_offline_diagnostic_packages")(project_root=self._project_root, limit=20)
    protected_packages = _page_attr("list_protected_diagnostic_packages")(project_root=self._project_root, limit=20)
    observations = _page_attr("list_model_release_observations")(project_root=self._project_root)
    rollback_approvals = _page_attr("list_model_rollback_approvals")(project_root=self._project_root, limit=20)
    risks = _page_attr("list_model_release_risk_assessments")(project_root=self._project_root, limit=20)
    advices = _page_attr("list_remote_assistance_advices")(project_root=self._project_root, limit=20)
    sla_events = _page_attr("list_remote_advice_sla_events")(project_root=self._project_root, limit=20)
    multi_sites = _page_attr("list_multi_site_ops_overview")(project_root=self._project_root, limit=20)
    duty_reports = _page_attr("list_production_duty_daily_reports")(project_root=self._project_root, limit=20)
    storage_records = _page_attr("list_ops_center_storage_tiering_records")(project_root=self._project_root, limit=20)
    selected_type = str(self._timeline_filter_combo.currentData() or "全部")
    timeline = _page_attr("build_ops_closed_loop_timeline")(
        project_root=self._project_root,
        event_type=selected_type,
        limit=50,
    )
    self._timeline_records = list(timeline)
    self._refresh_support_panel()

    self._guard_card.set_value(str(len(guard_events)), "运行守护触发的消息推送与工单")
    latest_correlation = correlations[0] if correlations else None
    self._correlation_card.set_value(str(len(correlations)), latest_correlation.verdict if latest_correlation else "暂无分析")
    latest_inspection = inspections[0] if inspections else None
    self._inspection_card.set_value(str(len(inspections)), latest_inspection.status if latest_inspection else "暂无巡检")
    latest_log = log_reports[0] if log_reports else None
    self._log_card.set_value(str(len(log_reports)), f"最近扫描 {latest_log.total_lines} 行" if latest_log else "暂无报告")
    latest_package = packages[0] if packages else None
    if latest_package:
        detail = f"脱敏 {latest_package.redaction_count} 次 | {latest_package.zip_path}"
    else:
        detail = "暂无诊断包"
    self._diagnostic_card.set_value(str(len(packages)), detail)
    latest_protected = protected_packages[0] if protected_packages else None
    self._protected_card.set_value(
        str(len(protected_packages)),
        (
            f"{latest_protected.packaging_format} | {latest_protected.access_code_hint}"
            if latest_protected
            else "暂无访问码保护包"
        ),
    )
    latest_storage = storage_records[0] if storage_records else None
    self._storage_card.set_value(
        str(len(storage_records)),
        (
            f"热层 {latest_storage.hot_file_total} / 冷层 {latest_storage.cold_file_total} | {latest_storage.archive_zip_path or latest_storage.archive_dir}"
            if latest_storage
            else "暂无冷热分层归档"
        ),
    )
    self._timeline_card.set_value(str(len(timeline)), f"当前筛选：{selected_type}")
    latest_observation = observations[0] if observations else None
    pending_rollbacks = [item for item in rollback_approvals if getattr(item, "status", "") in {"待审批", "待二审"}]
    observation_detail = latest_observation.verdict if latest_observation else "暂无观察"
    if pending_rollbacks:
        latest_pending = pending_rollbacks[0]
        approved_count = len(getattr(latest_pending, "current_approvers", []) or [])
        required = int(getattr(latest_pending, "required_approvers", 2) or 2)
        observation_detail = f"待审批 {len(pending_rollbacks)} 条 | {approved_count}/{required} 人"
    self._observation_card.set_value(str(len(observations)), observation_detail)
    latest_risk = risks[0] if risks else None
    self._risk_card.set_value(
        f"{latest_risk.risk_score:.1f}" if latest_risk else "--",
        f"{latest_risk.risk_level}风险 | {latest_risk.report_path}" if latest_risk else "暂无发布风险评分",
    )
    latest_advice = advices[0] if advices else None
    self._advice_card.set_value(
        str(len(advices)),
        (
            f"建议 {latest_advice.suggestion_count} 条 | "
            f"工单 {len(getattr(latest_advice, 'ticket_ids', []) or [])} 个 | "
            f"SLA {getattr(latest_advice, 'sla_hours', 24)} 小时"
        )
        if latest_advice
        else "暂无建议",
    )
    latest_sla = sla_events[0] if sla_events else None
    self._sla_card.set_value(
        str(len(sla_events)),
        (
            f"{latest_sla.event_type} | {latest_sla.assignee or '现场负责人'} | {latest_sla.due_at or '-'}"
            if latest_sla
            else "暂无 SLA 联动记录"
        ),
    )
    latest_site = multi_sites[0] if multi_sites else None
    self._multi_site_card.set_value(
        str(len(multi_sites)),
        f"{latest_site.site_name}：{latest_site.risk_level}风险 {latest_site.risk_score:.1f}" if latest_site else "暂无多站点总览",
    )
    latest_duty = duty_reports[0] if duty_reports else None
    self._duty_card.set_value(str(len(duty_reports)), latest_duty.report_date if latest_duty else "暂无日报")

    rows = [
        (item.event_type, item.occurred_at, item.status or item.title, item.reference or item.summary)
        for item in timeline
    ]
    self._record_table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0 and row < len(self._timeline_records):
                item.setData(0x0100, getattr(self._timeline_records[row], "event_id", ""))
            self._record_table.setItem(row, col, item)

    detail_lines = [
        "运维闭环中心说明：",
        "- 运行守护联动会在内存持续增长、线程过多、FPS 过低时生成消息推送和处置工单。",
        "- 三方关联分析会把模型发布、数据集版本、FPS 和告警变化放在同一份中文报告里。",
        "- 现场巡检模板适合交付前、换模型前、启用摄像头前、恢复备份前一键留档。",
        "- 日志异常归类会按摄像头、模型、配置、资源、权限给出中文修复建议。",
        "- 离线诊断包默认启用脱敏，隐藏本机路径、账号、Webhook、邮箱、IP 和外部 URL。",
        "- 访问码诊断包会在脱敏基础上增加访问码保护，适合发给外部人员远程协助。",
        "- 冷热分层会把 ops_center 的老报表复制到 archive 并打包压缩，保持在线路径兼容不受影响。",
        "- 闭环时间线可按事件类型筛选，串起运行守护、模型发布、数据版本、工单、日志、诊断包和日报。",
        "- 上线观察窗口会后台定时评估 30 分钟、2 小时、24 小时表现，并给出是否建议回滚。",
        f"- 当前待审批回滚建议：{len(pending_rollbacks)} 条，支持一审、二审、驳回和审计导出。",
        "- 发布风险评分会综合验证指标、数据质量、工单、资源、备份和稳定性巡检给出发布建议。",
        "- 远程协助建议导入后会先映射成工单模板、责任人和处理 SLA，再一键转工单。",
        "- SLA 联动会在临近超时、需要催办或已逾期时自动生成中文提醒记录；逾期后会生成升级工单、推送消息中心并写入值班日报。",
        "- 多站点总览会把多个站点的模型、摄像头、工单、备份和稳定性风险集中排序；未配置站点注册表时默认只统计本站点。",
        "- 生产值班日报会汇总摄像头、告警、模型变化、数据治理和运行守护风险。",
    ]
    if pending_rollbacks:
        latest_approval = pending_rollbacks[0]
        detail_lines.extend(
            [
                "",
                "待审批回滚建议：",
                f"- 审批单号：{latest_approval.approval_id}",
                f"- 当前模型：{latest_approval.source_model_path or '-'}",
                f"- 建议回滚到：{latest_approval.rollback_target_model or '-'}",
                f"- 原因：{latest_approval.reason or latest_approval.risk_verdict or '-'}",
                f"- 当前审批人：{'、'.join(getattr(latest_approval, 'current_approvers', []) or []) or '-'}",
                f"- 审批进度：{len(getattr(latest_approval, 'current_approvers', []) or [])}/{int(getattr(latest_approval, 'required_approvers', 2) or 2)}",
                f"- 审批超时：{getattr(latest_approval, 'expires_at', '') or '-'}",
            ]
        )
    if latest_advice is not None:
        detail_lines.extend(
            [
                "",
                "远程协助工单映射：",
                f"- 模板：{getattr(latest_advice, 'ticket_template_name', '') or '未映射'}",
                f"- 责任人：{getattr(latest_advice, 'suggested_assignee', '') or '现场负责人'}",
                f"- SLA：{getattr(latest_advice, 'sla_hours', 24)} 小时",
                f"- 截止时间：{getattr(latest_advice, 'sla_due_at', '') or '-'}",
            ]
        )
    if latest_sla is not None:
        detail_lines.extend(
            [
                "",
                "最近一次 SLA 联动：",
                f"- 类型：{latest_sla.event_type}",
                f"- 工单：{latest_sla.ticket_id}",
                f"- 责任人：{latest_sla.assignee or '现场负责人'}",
                f"- 截止时间：{latest_sla.due_at or '-'}",
                f"- 摘要：{latest_sla.summary or '-'}",
                f"- 升级工单：{getattr(latest_sla, 'escalation_ticket_id', '') or '-'}",
                f"- 消息推送：{'已推送' if bool(getattr(latest_sla, 'notification_sent', False)) else '未推送'}",
                f"- 值班日报：{getattr(latest_sla, 'duty_report_path', '') or '-'}",
            ]
        )
    if latest_storage is not None:
        detail_lines.extend(
            [
                "",
                "最近一次冷热分层：",
                f"- 保留策略：近 {latest_storage.retention_days} 天",
                f"- 热层文件：{latest_storage.hot_file_total} 个",
                f"- 冷层文件：{latest_storage.cold_file_total} 个",
                f"- 归档目录：{latest_storage.archive_dir or '-'}",
                f"- 压缩包：{latest_storage.archive_zip_path or '-'}",
            ]
        )
    self._detail_text.setPlainText("\n".join(detail_lines))
    if not self._select_record_from_navigation_context():
        self._status_lbl.setText("运维闭环记录已刷新。")


_REFRESH_METHODS = (
    "apply_navigation_context",
    "_refresh_support_panel",
    "_select_record_from_navigation_context",
    "_refresh_records",
)


def install_ops_closed_loop_page_refresh(page_cls) -> None:
    for name in _REFRESH_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_ops_closed_loop_page_refresh"]
