#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclass records for ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class OpsCenterStoragePolicy:
    """ops_center 冷热分层策略。"""

    policy_id: str
    updated_at: str
    retention_days: int = 30
    archive_retention_days: int = 120
    hot_index_limit: int = 200
    cleanup_enabled: bool = True
    compress: bool = True
    notes: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsCenterStorageRestoreRecord:
    """ops_center 归档恢复记录。"""

    restore_id: str
    restored_at: str
    tiering_id: str
    restore_dir: str
    restored_file_total: int = 0
    source_archive_dir: str = ""
    manifest_path: str = ""
    notes: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsLedgerSQLiteSnapshot:
    """ops_center SQLite 镜像索引同步快照。"""

    snapshot_id: str
    generated_at: str
    db_path: str
    indexed_modules: int = 0
    record_count: int = 0
    file_count: int = 0
    total_bytes: int = 0
    markdown_path: str = ""
    json_path: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsLedgerModuleBackupRecord:
    """ops_center SQLite 单模块备份/恢复记录。"""

    backup_id: str
    created_at: str
    module: str
    mode: str = "备份"
    record_count: int = 0
    backup_zip_path: str = ""
    manifest_path: str = ""
    status: str = "已完成"
    summary: str = ""

@dataclass(slots=True)
class OpsGlobalSearchResult:
    """全局运维搜索结果。"""

    result_id: str
    module: str
    title: str
    summary: str = ""
    matched_text: str = ""
    occurred_at: str = ""
    status: str = ""
    reference_path: str = ""
    target_page: str = ""
    score: float = 0.0
    tags: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsLedgerAutoSyncState:
    """ops_center SQLite 镜像自动增量同步状态。"""

    enabled: bool = True
    interval_minutes: int = 5
    last_sync_at: str = ""
    last_snapshot_id: str = ""
    last_record_count: int = 0
    last_status: str = "等待同步"
    last_error: str = ""
    pending_reason: str = ""
    updated_at: str = ""

@dataclass(slots=True)
class OpsLedgerSyncMetric:
    """SQLite 台账同步可观测记录。"""

    metric_id: str
    started_at: str
    finished_at: str
    mode: str = "增量"
    reason: str = ""
    duration_ms: float = 0.0
    changed_file_count: int = 0
    scanned_file_count: int = 0
    record_count: int = 0
    indexed_modules: int = 0
    db_size_bytes: int = 0
    status: str = "成功"
    error: str = ""
    snapshot_id: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsLedgerSlowQueryRecord:
    """SQLite 台账慢查询记录。"""

    query_id: str
    created_at: str
    query: str = ""
    filters: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    result_count: int = 0
    threshold_ms: float = 0.0
    summary: str = ""

@dataclass(slots=True)
class OpsGovernanceSearchExport:
    """全局运维搜索导出记录。"""

    export_id: str
    created_at: str
    query: str = ""
    filters: dict[str, Any] = field(default_factory=dict)
    result_count: int = 0
    csv_path: str = ""
    markdown_path: str = ""

@dataclass(slots=True)
class OpsSearchTemplateRecord:
    """全局搜索收藏与查询模板。"""

    template_id: str
    name: str
    created_at: str
    updated_at: str
    query: str = ""
    filters: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    use_count: int = 0
    last_used_at: str = ""
    note: str = ""
    group_name: str = "默认分组"
    site_group: str = "全部站点"
    risk_level: str = "全部风险"
    scenario: str = "通用场景"
    shared: bool = False
    tags: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsGovernanceDashboardSnapshot:
    """运维治理首页总览快照。"""

    snapshot_id: str
    generated_at: str
    sqlite_record_count: int = 0
    sqlite_module_count: int = 0
    pending_issue_count: int = 0
    high_risk_change_count: int = 0
    latest_review_verdict: str = ""
    latest_review_recommendation: str = ""
    search_hotwords: list[str] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsGovernanceReportBundle:
    """运维治理报告导出结果。"""

    report_id: str
    generated_at: str
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsCenterCompressionRecord:
    """ops_center 长期运行数据压缩与索引维护记录。"""

    compression_id: str
    created_at: str
    month_label: str = ""
    retention_days: int = 30
    archived_file_count: int = 0
    archived_bytes: int = 0
    archive_dir: str = ""
    archive_zip_path: str = ""
    db_size_before: int = 0
    db_size_after: int = 0
    rebuilt_sqlite: bool = False
    vacuumed: bool = False
    cold_query_index_path: str = ""
    markdown_path: str = ""
    json_path: str = ""
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsGovernanceInspectionScheduleRecord:
    """治理中心自动巡检与日报投递计划。"""

    schedule_id: str
    updated_at: str
    enabled: bool = True
    interval_hours: int = 24
    last_run_at: str = ""
    next_run_at: str = ""
    last_status: str = "等待巡检"
    last_report_id: str = ""
    deliver_to_inbox: bool = True
    message_type: str = "治理巡检"
    site_scope: str = "全部站点"
    risk_threshold: str = "提醒"
    note: str = ""

@dataclass(slots=True)
class OpsGovernanceInspectionRunRecord:
    """治理中心自动巡检与日报投递记录。"""

    run_id: str
    generated_at: str
    schedule_id: str = ""
    status: str = "已完成"
    risk_level: str = "提醒"
    report_id: str = ""
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    summary: str = ""
    issue_count: int = 0
    slow_query_count: int = 0
    failed_sync_count: int = 0
    pending_approval_count: int = 0
    inbox_message_id: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsLedgerIndexHealthAdvice:
    """SQLite 索引健康分析与自修复建议。"""

    advice_id: str
    generated_at: str
    status: str = "健康"
    risk_level: str = "低"
    slow_query_count: int = 0
    failed_sync_count: int = 0
    avg_sync_duration_ms: float = 0.0
    db_size_bytes: int = 0
    record_count: int = 0
    recommended_actions: list[str] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsLedgerIndexRepairRecord:
    """SQLite 索引维护执行留痕。"""

    repair_id: str
    created_at: str
    status: str = "已完成"
    db_size_before: int = 0
    db_size_after: int = 0
    snapshot_id: str = ""
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsConfigApprovalSlaReminderRecord:
    """配置审批 SLA 超时与复盘提醒。"""

    reminder_id: str
    created_at: str
    approval_id: str
    due_at: str = ""
    status: str = "待处理"
    severity: str = "提醒"
    title: str = ""
    summary: str = ""
    target_page: str = "ops_config_approval"
    markdown_path: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsCenterColdRestorePreview:
    """冷数据恢复预览。"""

    preview_id: str
    generated_at: str
    keyword: str = ""
    month: str = ""
    restore_dir: str = ""
    item_count: int = 0
    items: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""

@dataclass(slots=True)
class OpsCenterColdRestoreRecord:
    """冷数据恢复到临时查看区的执行记录。"""

    restore_id: str
    restored_at: str
    preview_id: str = ""
    restore_dir: str = ""
    restored_file_count: int = 0
    skipped_file_count: int = 0
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)

@dataclass(slots=True)
class OpsGovernanceTrendPoint:
    """治理中心趋势单日指标。"""

    date: str
    avg_sync_duration_ms: float = 0.0
    slow_query_count: int = 0
    failed_sync_count: int = 0
    pending_approval_count: int = 0
    compression_bytes: int = 0

@dataclass(slots=True)
class OpsGovernanceTrendSnapshot:
    """治理趋势图表快照。"""

    trend_id: str
    generated_at: str
    days: int = 7
    points: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsGovernanceSafetyPreview:
    """治理自动执行安全阀预演。"""

    preview_id: str
    generated_at: str
    action_key: str
    title: str = ""
    target: str = ""
    risk_score: float = 0.0
    risk_level: str = "低"
    requires_confirmation: bool = True
    impacted_items: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsGovernanceSafetyExecutionRecord:
    """治理自动执行安全阀执行留痕。"""

    execution_id: str
    executed_at: str
    preview_id: str = ""
    action_key: str = ""
    title: str = ""
    status: str = "等待确认"
    confirmed: bool = False
    risk_score: float = 0.0
    risk_level: str = "低"
    summary: str = ""
    report_path: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsKnowledgeArticle:
    """运维知识库与修复手册条目。"""

    article_id: str
    updated_at: str
    category: str
    issue_type: str
    title: str
    symptoms: list[str] = field(default_factory=list)
    causes: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    related_actions: list[str] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    use_count: int = 0
    last_used_at: str = ""

@dataclass(slots=True)
class OpsRootCauseGraph:
    """异常根因关系图。"""

    graph_id: str
    generated_at: str
    keyword: str = ""
    days: int = 30
    risk_level: str = "提醒"
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsReportSubscriptionRecord:
    """报告订阅与分发配置。"""

    subscription_id: str
    name: str
    updated_at: str
    enabled: bool = True
    report_types: list[str] = field(default_factory=list)
    site_group: str = "全部站点"
    risk_level: str = "全部风险"
    delivery_channel: str = "消息中心"
    last_delivered_at: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsReportDistributionRecord:
    """报告订阅分发留痕。"""

    distribution_id: str
    delivered_at: str
    subscription_id: str = ""
    subscription_name: str = ""
    report_type: str = ""
    report_id: str = ""
    report_path: str = ""
    status: str = "已分发"
    target_scope: str = "全部站点"
    summary: str = ""
    inbox_message_id: str = ""

@dataclass(slots=True)
class OpsCapacityForecastRecord:
    """ops_center 容量预测与保留策略推荐。"""

    forecast_id: str
    generated_at: str
    days: int = 30
    hot_bytes: int = 0
    cold_bytes: int = 0
    total_bytes: int = 0
    avg_daily_growth_bytes: int = 0
    predicted_30d_bytes: int = 0
    recommended_retention_days: int = 30
    recommended_maintenance_hour: int = 3
    risk_level: str = "低"
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsAssetLifecycleRecord:
    """现场资产生命周期台账。"""

    asset_id: str
    asset_type: str
    asset_key: str
    asset_name: str
    status: str = "在用"
    created_at: str = ""
    updated_at: str = ""
    version: str = ""
    source: str = ""
    owner: str = "系统"
    relation_keys: list[str] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

@dataclass(slots=True)
class OpsConfigImpactReport:
    """配置变更影响预估报告。"""

    report_id: str
    generated_at: str
    change_type: str
    target: str = ""
    affected_sites: int = 0
    affected_cameras: int = 0
    affected_rules: int = 0
    affected_schedules: int = 0
    affected_reports: int = 0
    risk_level: str = "低"
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsConfigChangeApprovalRecord:
    """配置变更审批预演闭环记录。"""

    approval_id: str
    created_at: str
    updated_at: str
    impact_report_id: str
    change_type: str
    target: str = ""
    risk_level: str = "低"
    status: str = "待审批"
    preview_summary: str = ""
    execution_summary: str = ""
    review_report_id: str = ""
    markdown_path: str = ""
    json_path: str = ""
    note: str = ""
    decision_log: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    due_at: str = ""
    sla_hours: int = 24
    overdue: bool = False
    reminder_count: int = 0
    last_reminded_at: str = ""

@dataclass(slots=True)
class OpsQuickFixIssue:
    """现场问题快速修复中心的单个问题。"""

    issue_id: str
    detected_at: str
    category: str
    title: str
    severity: str = "提醒"
    summary: str = ""
    suggestion: str = ""
    action_key: str = ""
    status: str = "待处理"
    reference_path: str = ""

@dataclass(slots=True)
class OpsQuickFixRunRecord:
    """现场问题快速修复中心执行记录。"""

    run_id: str
    generated_at: str
    issue_count: int = 0
    high_count: int = 0
    fixed_count: int = 0
    markdown_path: str = ""
    json_path: str = ""
    issues: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsQuickFixActionCandidate:
    """现场问题一键修复动作库候选动作。"""

    action_key: str
    issue_id: str
    title: str
    category: str = ""
    severity: str = "提醒"
    requires_confirmation: bool = False
    summary: str = ""
    suggestion: str = ""
    reference_path: str = ""

@dataclass(slots=True)
class OpsQuickFixActionPreview:
    """现场修复动作执行前预览。"""

    preview_id: str
    created_at: str
    issue_id: str
    action_key: str
    title: str
    requires_confirmation: bool = False
    impacted_items: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsQuickFixActionRecord:
    """现场问题一键修复动作执行留痕。"""

    action_id: str
    created_at: str
    issue_id: str
    action_key: str
    title: str
    status: str = "已记录"
    summary: str = ""
    report_path: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class ModelReleaseEffectReviewV2Report:
    """模型上线效果自动复盘二期报告。"""

    report_id: str
    generated_at: str
    release_id: str = ""
    model_path: str = ""
    verdict: str = "样本不足"
    keep_recommendation: str = "继续观察"
    fps_delta: float = 0.0
    alert_delta: int = 0
    risk_score: float = 0.0
    before_after_rows: list[dict[str, Any]] = field(default_factory=list)
    camera_rows: list[dict[str, Any]] = field(default_factory=list)
    class_rows: list[dict[str, Any]] = field(default_factory=list)
    dataset_rows: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    html_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsPeriodicDigestScheduleRecord:
    """周报/月报自动运营排程记录。"""

    schedule_id: str
    created_at: str
    updated_at: str
    period_type: str
    site_filter: str = ""
    site_scope_label: str = "全部站点"
    hour: int = 9
    minute: int = 0
    enabled: bool = True
    auto_archive: bool = True
    last_run_at: str = ""
    next_run_at: str = ""
    last_report_id: str = ""
    distribution_targets: list[str] = field(default_factory=list)
    note: str = ""


__all__ = [
    'OpsCenterStoragePolicy',
    'OpsCenterStorageRestoreRecord',
    'OpsLedgerSQLiteSnapshot',
    'OpsLedgerModuleBackupRecord',
    'OpsGlobalSearchResult',
    'OpsLedgerAutoSyncState',
    'OpsLedgerSyncMetric',
    'OpsLedgerSlowQueryRecord',
    'OpsGovernanceSearchExport',
    'OpsSearchTemplateRecord',
    'OpsGovernanceDashboardSnapshot',
    'OpsGovernanceReportBundle',
    'OpsCenterCompressionRecord',
    'OpsGovernanceInspectionScheduleRecord',
    'OpsGovernanceInspectionRunRecord',
    'OpsLedgerIndexHealthAdvice',
    'OpsLedgerIndexRepairRecord',
    'OpsConfigApprovalSlaReminderRecord',
    'OpsCenterColdRestorePreview',
    'OpsCenterColdRestoreRecord',
    'OpsGovernanceTrendPoint',
    'OpsGovernanceTrendSnapshot',
    'OpsGovernanceSafetyPreview',
    'OpsGovernanceSafetyExecutionRecord',
    'OpsKnowledgeArticle',
    'OpsRootCauseGraph',
    'OpsReportSubscriptionRecord',
    'OpsReportDistributionRecord',
    'OpsCapacityForecastRecord',
    'OpsAssetLifecycleRecord',
    'OpsConfigImpactReport',
    'OpsConfigChangeApprovalRecord',
    'OpsQuickFixIssue',
    'OpsQuickFixRunRecord',
    'OpsQuickFixActionCandidate',
    'OpsQuickFixActionPreview',
    'OpsQuickFixActionRecord',
    'ModelReleaseEffectReviewV2Report',
    'OpsPeriodicDigestScheduleRecord',
]
