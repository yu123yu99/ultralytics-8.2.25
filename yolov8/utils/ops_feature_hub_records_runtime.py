#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclass records for ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelReleaseRiskAssessment:
    """模型发布前/发布后的风险评分记录。"""

    assessment_id: str
    generated_at: str
    model_path: str = ""
    release_id: str = ""
    dataset_path: str = ""
    risk_score: float = 0.0
    risk_level: str = "低"
    validation_map50: float = 0.0
    dataset_score: float = 0.0
    open_ticket_total: int = 0
    resource_queue_waiting: int = 0
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    report_path: str = ""

@dataclass(slots=True)
class RuntimeGuardAlertEvent:
    """运行守护告警联动记录。"""

    event_id: str
    created_at: str
    category: str
    severity: str
    summary: str
    details: str = ""
    ticket_id: str = ""
    notification_sent: bool = False
    notification_dispatch_accepted: bool = False
    notification_pending: bool = False
    notification_channel_results: dict[str, bool | None] = field(default_factory=dict)
    notification_channel_attempts: dict[str, int] = field(default_factory=dict)
    notification_pending_channels: list[str] = field(default_factory=list)
    notification_failed_channels: list[str] = field(default_factory=list)
    notification_delivered_at: str = ""
    notification_dead_letter: bool = False
    notification_dead_letter_at: str = ""
    notification_dead_letter_cycle: int = 0
    notification_escalation_ticket_id: str = ""
    notification_escalation_level: int = 0
    notification_escalation_assignee: str = ""
    notification_escalation_recovered_at: str = ""
    notification_requeue_count: int = 0
    notification_last_requeued_at: str = ""
    notification_last_requeued_by: str = ""
    suggestions: list[str] = field(default_factory=list)
    sample_at: str = ""
    metric_value: float = 0.0
    status: str = "待确认"
    acknowledged_at: str = ""
    acknowledged_by: str = ""
    recovered_at: str = ""
    recovered_by: str = ""
    resolution_note: str = ""
    notification_attempt_count: int = 0
    last_notification_attempt_at: str = ""
    notification_error: str = ""


@dataclass(slots=True)
class RuntimeGuardNotificationDeliveryRecord:
    """One completed Runtime Guard notification delivery attempt."""

    delivery_id: str
    event_id: str
    attempt_number: int
    attempted_at: str
    completed_at: str
    latency_ms: float = 0.0
    status: str = "failed"
    channels: list[str] = field(default_factory=list)
    channel_results: dict[str, bool | None] = field(default_factory=dict)
    channel_latency_ms: dict[str, float] = field(default_factory=dict)
    failed_channels: list[str] = field(default_factory=list)
    sla_ms: float = 0.0
    sla_breached: bool = False
    error: str = ""
    dead_letter: bool = False
    escalation_ticket_id: str = ""
    escalation_level: int = 0
    escalation_assignee: str = ""

@dataclass(slots=True)
class MultiSiteHealthPredictionFollowupRecord:
    """健康预测自动联动记录。"""

    event_id: str
    created_at: str
    site_id: str
    site_name: str
    group_name: str = ""
    risk_level: str = "低"
    predicted_risk_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    notification_dispatch_accepted: bool = False
    notification_pending: bool = False
    notification_sent: bool = False
    notification_channel_results: dict[str, bool | None] = field(default_factory=dict)
    notification_error: str = ""
    notification_completed_at: str = ""
    notification_attempt_id: str = ""
    notification_attempt_started_at: str = ""
    inspection_task_id: str = ""
    inspection_report_path: str = ""
    prediction_report_path: str = ""
    report_path: str = ""
    status: str = "已联动"

@dataclass(slots=True)
class OpsCorrelationReport:
    """模型、数据、运行三方关联分析报告。"""

    report_id: str
    generated_at: str
    release_id: str = ""
    model_path: str = ""
    dataset_snapshot_id: str = ""
    dataset_name: str = ""
    before_fps: float = 0.0
    after_fps: float = 0.0
    before_alerts: int = 0
    after_alerts: int = 0
    quality_score: float = 0.0
    verdict: str = ""
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class FieldInspectionTaskRecord:
    """现场巡检任务模板执行记录。"""

    task_id: str
    template_key: str
    template_name: str
    created_at: str
    status: str = "已完成"
    passed: int = 0
    failed: int = 0
    warnings: int = 0
    report_path: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class LogAnomalyReport:
    """日志异常智能归类报告。"""

    report_id: str
    generated_at: str
    source_count: int = 0
    total_lines: int = 0
    categories: dict[str, dict[str, Any]] = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OfflineDiagnosticPackage:
    """离线诊断包记录。"""

    package_id: str
    created_at: str
    package_dir: str
    zip_path: str = ""
    manifest_path: str = ""
    summary_path: str = ""
    included_files: list[str] = field(default_factory=list)
    issue_count: int = 0
    redaction_enabled: bool = True
    redaction_count: int = 0
    share_note: str = ""

@dataclass(slots=True)
class ProtectedDiagnosticPackage:
    """访问码保护的诊断包记录。"""

    package_id: str
    created_at: str
    source_package_id: str
    protected_path: str
    manifest_path: str = ""
    source_zip_path: str = ""
    encryption_method: str = "访问码加密"
    access_code_hint: str = ""
    access_code_hash: str = ""
    size_bytes: int = 0
    redaction_enabled: bool = True
    access_code: str = ""
    packaging_format: str = "diagpkg"
    checksum_sha256: str = ""
    share_audit_id: str = ""
    share_audit_path: str = ""

@dataclass(slots=True)
class DiagnosticShareAuditRecord:
    """诊断包分享审计记录。"""

    audit_id: str
    created_at: str
    package_id: str
    protected_path: str
    packaging_format: str = ""
    checksum_sha256: str = ""
    share_note: str = ""
    access_code_hint: str = ""
    manifest_path: str = ""

@dataclass(slots=True)
class OpsTimelineEvent:
    """运维闭环时间线事件。"""

    event_id: str
    occurred_at: str
    event_type: str
    title: str
    summary: str = ""
    status: str = ""
    reference: str = ""

@dataclass(slots=True)
class ModelReleaseObservationRecord:
    """模型发布后观察窗口评估记录。"""

    observation_id: str
    release_id: str
    window_key: str
    window_label: str
    generated_at: str
    release_at: str
    model_path: str = ""
    status: str = "观察中"
    verdict: str = ""
    before_fps: float = 0.0
    after_fps: float = 0.0
    before_alerts: int = 0
    after_alerts: int = 0
    ticket_id: str = ""
    notification_dispatch_accepted: bool = False
    notification_pending: bool = False
    notification_sent: bool = False
    notification_channel_results: dict[str, bool | None] = field(default_factory=dict)
    notification_error: str = ""
    notification_completed_at: str = ""
    notification_attempt_id: str = ""
    notification_attempt_started_at: str = ""
    rollback_approval_id: str = ""
    rollback_status: str = ""
    rollback_target_model: str = ""
    suggestions: list[str] = field(default_factory=list)
    report_path: str = ""

@dataclass(slots=True)
class ModelRollbackApprovalRecord:
    """模型高风险上线后的回滚审批记录。"""

    approval_id: str
    created_at: str
    updated_at: str
    release_id: str
    observation_id: str = ""
    window_label: str = ""
    source_model_path: str = ""
    rollback_target_model: str = ""
    risk_verdict: str = ""
    reason: str = ""
    status: str = "待审批"
    ticket_id: str = ""
    report_path: str = ""
    required_approvers: int = 2
    current_approvers: list[str] = field(default_factory=list)
    approval_notes: list[str] = field(default_factory=list)
    approved_by: str = ""
    approved_at: str = ""
    executed_at: str = ""
    execution_note: str = ""
    expires_at: str = ""
    rejected_by: str = ""
    rejected_at: str = ""
    rejection_reason: str = ""
    audit_report_path: str = ""

@dataclass(slots=True)
class ModelReleaseObservationScheduleState:
    """上线观察窗口后台调度状态。"""

    scheduler_id: str
    last_run_at: str = ""
    next_run_at: str = ""
    produced_count: int = 0
    status: str = "等待调度"

@dataclass(slots=True)
class RemoteAssistanceAdviceRecord:
    """远程协助建议导入记录。"""

    advice_id: str
    imported_at: str
    source_path: str
    status: str = "已导入"
    suggestion_count: int = 0
    suggestions: list[str] = field(default_factory=list)
    extract_dir: str = ""
    report_path: str = ""
    ticket_ids: list[str] = field(default_factory=list)
    ticket_template_name: str = ""
    suggested_assignee: str = ""
    sla_hours: int = 24
    sla_due_at: str = ""
    work_order_summary: str = ""
    sla_event_ids: list[str] = field(default_factory=list)
    last_sla_status: str = ""
    last_sla_check_at: str = ""
    escalated_ticket_ids: list[str] = field(default_factory=list)

@dataclass(slots=True)
class RemoteAdviceSLAEventRecord:
    """远程建议工单 SLA 联动记录。"""

    event_id: str
    created_at: str
    advice_id: str
    ticket_id: str
    event_type: str
    status: str
    assignee: str = ""
    due_at: str = ""
    summary: str = ""
    report_path: str = ""
    escalation_ticket_id: str = ""
    notification_dispatch_accepted: bool = False
    notification_pending: bool = False
    notification_sent: bool = False
    notification_channel_results: dict[str, bool | None] = field(default_factory=dict)
    notification_error: str = ""
    notification_completed_at: str = ""
    notification_attempt_id: str = ""
    notification_attempt_started_at: str = ""
    duty_report_path: str = ""

@dataclass(slots=True)
class ModelRollbackAuditBundle:
    """回滚审批审计导出结果。"""

    export_id: str
    generated_at: str
    approval_count: int = 0
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class ProductionDutyDailyReport:
    """生产值班日报记录。"""

    report_id: str
    report_date: str
    generated_at: str
    camera_total: int = 0
    alert_total: int = 0
    open_ticket_total: int = 0
    model_release_total: int = 0
    dataset_governance_total: int = 0
    runtime_guard_total: int = 0
    stability_risk_total: int = 0
    sla_event_total: int = 0
    sla_escalation_total: int = 0
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsCenterStorageTieringRecord:
    """ops_center 数据冷热分层归档记录。"""

    tiering_id: str
    created_at: str
    retention_days: int = 30
    hot_file_total: int = 0
    cold_file_total: int = 0
    hot_bytes: int = 0
    cold_bytes: int = 0
    archive_dir: str = ""
    archive_zip_path: str = ""
    markdown_path: str = ""
    json_path: str = ""
    category_totals: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsInboxMessage:
    """运维消息收件箱消息。"""

    message_id: str
    created_at: str
    updated_at: str
    source_type: str
    source_id: str
    title: str
    summary: str = ""
    severity: str = "提醒"
    status: str = "待办"
    target_page: str = ""
    site_id: str = ""
    site_name: str = ""
    camera_id: str = ""
    camera_label: str = ""
    ticket_id: str = ""
    reference_path: str = ""
    converted_ticket_id: str = ""
    read_at: str = ""
    priority: int = 5
    priority_label: str = "普通"
    duplicate_count: int = 1
    merged_source_ids: list[str] = field(default_factory=list)
    reminder_count: int = 0
    last_reminded_at: str = ""
    push_status: str = "待推送"
    pushed_at: str = ""
    fingerprint: str = ""
    tags: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPeriodicDigestReport:
    """周报/月报中心台账记录。"""

    report_id: str
    generated_at: str
    period_type: str
    period_label: str
    start_at: str
    end_at: str
    runtime_guard_total: int = 0
    health_prediction_total: int = 0
    observation_total: int = 0
    batch_failure_total: int = 0
    validation_total: int = 0
    acceptance_total: int = 0
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    site_filter: str = ""
    site_scope_label: str = "全部站点"
    archived: bool = False
    archived_at: str = ""
    archive_dir: str = ""
    signoff_status: str = "待签收"
    signed_by: str = ""
    signed_at: str = ""
    distribution_records: list[dict[str, Any]] = field(default_factory=list)
    schedule_id: str = ""
    summary_items: list[str] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteEffectComparisonRow:
    """多站点效果对比单行。"""

    site_id: str
    site_name: str
    group_name: str = ""
    before_risk: float = 0.0
    after_risk: float = 0.0
    risk_delta: float = 0.0
    before_alerts: int = 0
    after_alerts: int = 0
    alert_delta: int = 0
    release_model: str = ""
    dataset_name: str = ""
    verdict: str = ""

@dataclass(slots=True)
class MultiSiteEffectComparisonReport:
    """多站点模型/数据/现场效果对比报告。"""

    report_id: str
    generated_at: str
    release_id: str = ""
    model_path: str = ""
    dataset_snapshot_id: str = ""
    dataset_name: str = ""
    before_fps: float = 0.0
    after_fps: float = 0.0
    fps_delta: float = 0.0
    improved_sites: int = 0
    regressed_sites: int = 0
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    verdict: str = ""
    suggestions: list[str] = field(default_factory=list)
    rows: list[MultiSiteEffectComparisonRow] = field(default_factory=list)
    camera_rows: list[dict[str, Any]] = field(default_factory=list)
    class_deltas: list[dict[str, Any]] = field(default_factory=list)
    model_diffs: list[dict[str, Any]] = field(default_factory=list)
    roi_rule_rows: list[dict[str, Any]] = field(default_factory=list)


__all__ = [
    'ModelReleaseRiskAssessment',
    'RuntimeGuardAlertEvent',
    'RuntimeGuardNotificationDeliveryRecord',
    'MultiSiteHealthPredictionFollowupRecord',
    'OpsCorrelationReport',
    'FieldInspectionTaskRecord',
    'LogAnomalyReport',
    'OfflineDiagnosticPackage',
    'ProtectedDiagnosticPackage',
    'DiagnosticShareAuditRecord',
    'OpsTimelineEvent',
    'ModelReleaseObservationRecord',
    'ModelRollbackApprovalRecord',
    'ModelReleaseObservationScheduleState',
    'RemoteAssistanceAdviceRecord',
    'RemoteAdviceSLAEventRecord',
    'ModelRollbackAuditBundle',
    'ProductionDutyDailyReport',
    'OpsCenterStorageTieringRecord',
    'OpsInboxMessage',
    'OpsPeriodicDigestReport',
    'MultiSiteEffectComparisonRow',
    'MultiSiteEffectComparisonReport',
]
