#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclass records for ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ProductionDashboardSnapshot:
    """生产驾驶舱总览快照。"""

    generated_at: str
    camera_total: int = 0
    camera_policy_enabled: int = 0
    latest_model: str = ""
    model_release_count: int = 0
    alert_ticket_total: int = 0
    alert_ticket_open: int = 0
    latest_validation_model: str = ""
    latest_validation_map50: float = 0.0
    best_dataset_name: str = ""
    best_dataset_score: float = 0.0
    schedule_total: int = 0
    due_schedule_total: int = 0
    latest_stability_status: str = ""
    latest_backup_dir: str = ""
    validation_trend: list[dict[str, Any]] = field(default_factory=list)
    stability_trend: list[dict[str, Any]] = field(default_factory=list)
    alert_top_categories: list[dict[str, Any]] = field(default_factory=list)
    abnormal_cameras: list[dict[str, Any]] = field(default_factory=list)
    release_timeline: list[dict[str, Any]] = field(default_factory=list)
    resource_queue_waiting: int = 0

@dataclass(slots=True)
class MultiSiteOpsSnapshot:
    """多站点运维总览记录。"""

    site_id: str
    site_name: str
    project_root: str
    generated_at: str
    camera_total: int = 0
    camera_policy_enabled: int = 0
    latest_model: str = ""
    open_ticket_total: int = 0
    latest_stability_status: str = ""
    latest_backup_dir: str = ""
    resource_queue_waiting: int = 0
    risk_score: float = 0.0
    risk_level: str = "低"
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteRegistrySite:
    """多站点注册表中的单个站点配置。"""

    site_id: str
    site_name: str
    project_root: str
    enabled: bool = True
    group_name: str = ""
    note: str = ""

@dataclass(slots=True)
class MultiSiteSyncPreview:
    """多站点模型/配置同步预览结果。"""

    site_id: str
    site_name: str
    project_root: str
    enabled: bool = True
    health_status: str = "正常"
    source_model_path: str = ""
    target_model_path: str = ""
    model_diff: bool = False
    source_camera_policy_count: int = 0
    target_camera_policy_count: int = 0
    camera_policy_diff_count: int = 0
    source_alert_rule_count: int = 0
    target_alert_rule_count: int = 0
    alert_rule_diff_count: int = 0
    sync_needed: bool = False
    last_synced_at: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteSyncRecord:
    """多站点模型/配置同步记录。"""

    sync_id: str
    created_at: str
    source_site_id: str
    source_site_name: str
    source_project_root: str
    target_site_id: str
    target_site_name: str
    target_project_root: str
    default_model_path: str = ""
    synced_default_model: bool = False
    synced_camera_policies: bool = False
    synced_alert_rules: bool = False
    camera_policy_count: int = 0
    alert_rule_count: int = 0
    checksum_sha256: str = ""
    status: str = "已完成"
    note: str = ""
    report_path: str = ""

@dataclass(slots=True)
class MultiSiteSyncExportBundle:
    """多站点同步筛选导出结果。"""

    export_id: str
    generated_at: str
    health_filter: str = "全部站点"
    target_count: int = 0
    markdown_path: str = ""
    csv_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class MultiSiteBatchTaskItem:
    """多站点批量任务中的单站点执行结果。"""

    site_id: str
    site_name: str
    group_name: str = ""
    project_root: str = ""
    status: str = "待执行"
    summary: str = ""
    report_path: str = ""
    task_result: str = ""

@dataclass(slots=True)
class MultiSiteBatchTaskRecord:
    """多站点批量任务执行记录。"""

    task_id: str
    created_at: str
    task_type: str
    site_group: str = "全部站点"
    note: str = ""
    total_sites: int = 0
    success_count: int = 0
    failed_count: int = 0
    report_path: str = ""
    item_count: int = 0
    started_at: str = ""
    finished_at: str = ""
    duration_seconds: float = 0.0
    source_schedule_id: str = ""
    source_queue_id: str = ""
    attempt_index: int = 0
    failure_categories: dict[str, int] = field(default_factory=dict)
    items: list[MultiSiteBatchTaskItem] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteBatchScheduleRecord:
    """多站点批量任务排程记录。"""

    schedule_id: str
    created_at: str
    updated_at: str
    task_type: str
    site_group: str = "全部站点"
    target_site_ids: list[str] = field(default_factory=list)
    hour: int = 2
    minute: int = 0
    enabled: bool = True
    retry_limit: int = 1
    retry_interval_minutes: int = 30
    inspection_template: str = "delivery"
    include_weights: bool = True
    validation_imgsz: int = 640
    priority: int = 5
    concurrency_key: str = ""
    resource_guard_enabled: bool = True
    note: str = ""
    last_run_at: str = ""
    next_run_at: str = ""
    last_status: str = "待执行"
    last_queue_id: str = ""
    total_runs: int = 0

@dataclass(slots=True)
class MultiSiteBatchQueueItem:
    """多站点批量任务队列项。"""

    queue_id: str
    created_at: str
    updated_at: str
    scheduled_for: str
    task_type: str
    site_group: str = "全部站点"
    target_site_ids: list[str] = field(default_factory=list)
    status: str = "排队中"
    attempts: int = 0
    max_retries: int = 0
    retry_interval_minutes: int = 30
    next_retry_at: str = ""
    note: str = ""
    source_schedule_id: str = ""
    inspection_template: str = "delivery"
    include_weights: bool = True
    validation_imgsz: int = 640
    priority: int = 5
    concurrency_key: str = ""
    paused: bool = False
    paused_reason: str = ""
    resource_guard_enabled: bool = True
    resource_guard_status: str = ""
    resource_guard_issues: list[str] = field(default_factory=list)
    failure_category: str = ""
    failure_suggestions: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    last_error: str = ""
    last_task_id: str = ""
    report_path: str = ""

@dataclass(slots=True)
class MultiSiteHealthSnapshotRecord:
    """多站点健康快照记录。"""

    snapshot_id: str
    recorded_at: str
    site_id: str
    site_name: str
    group_name: str = ""
    project_root: str = ""
    risk_score: float = 0.0
    risk_level: str = "低"
    open_ticket_total: int = 0
    alert_total: int = 0
    latest_stability_status: str = ""

@dataclass(slots=True)
class MultiSiteHealthTrendPoint:
    """多站点健康趋势单个采样点。"""

    date_label: str
    site_id: str
    site_name: str
    group_name: str = ""
    risk_score: float = 0.0
    risk_level: str = "低"
    open_ticket_total: int = 0
    alert_total: int = 0
    latest_stability_status: str = ""

@dataclass(slots=True)
class MultiSiteHealthTrendBundle:
    """多站点健康趋势报告。"""

    report_id: str
    generated_at: str
    period_days: int = 7
    site_filter: str = ""
    point_count: int = 0
    markdown_path: str = ""
    json_path: str = ""
    risk_trend: list[tuple[str, float]] = field(default_factory=list)
    alert_trend: list[tuple[str, int]] = field(default_factory=list)
    top_risk_sites: list[dict[str, Any]] = field(default_factory=list)
    alert_peak_days: list[dict[str, Any]] = field(default_factory=list)
    alert_calendar: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[dict[str, Any]] = field(default_factory=list)
    prediction_report_path: str = ""
    points: list[MultiSiteHealthTrendPoint] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteBatchCalendarEntry:
    """多站点批量任务日历入口。"""

    entry_id: str
    date_label: str
    time_label: str
    entry_type: str
    title: str
    status: str = ""
    site_group: str = ""
    task_type: str = ""
    reference_id: str = ""
    report_path: str = ""
    priority: int = 5
    color_hint: str = ""

@dataclass(slots=True)
class MultiSiteTopologyNode:
    """多站点运维拓扑节点。"""

    node_id: str
    label: str
    node_type: str
    group_name: str = ""
    status: str = ""
    risk_score: float = 0.0
    model_path: str = ""
    camera_total: int = 0
    open_ticket_total: int = 0
    x: float = 0.0
    y: float = 0.0

@dataclass(slots=True)
class MultiSiteTopologyEdge:
    """多站点运维拓扑连线。"""

    source_id: str
    target_id: str
    relation: str = "归属"
    status: str = ""

@dataclass(slots=True)
class MultiSiteTopologySnapshot:
    """多站点运维地图/拓扑快照。"""

    snapshot_id: str
    generated_at: str
    site_count: int = 0
    group_count: int = 0
    camera_total: int = 0
    high_risk_count: int = 0
    markdown_path: str = ""
    json_path: str = ""
    nodes: list[MultiSiteTopologyNode] = field(default_factory=list)
    edges: list[MultiSiteTopologyEdge] = field(default_factory=list)

@dataclass(slots=True)
class FieldAcceptanceScoreReport:
    """交付验收自动化评分报告。"""

    report_id: str
    generated_at: str
    score: float
    grade: str = "待评估"
    health_status: str = ""
    model_status: str = ""
    schedule_status: str = ""
    sla_status: str = ""
    backup_status: str = ""
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    checks: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    archived: bool = False
    archived_at: str = ""
    archive_dir: str = ""

@dataclass(slots=True)
class FieldAcceptanceScoreExportBundle:
    """验收评分历史台账导出结果。"""

    bundle_dir: str
    manifest_path: str
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    zip_path: str = ""
    report_count: int = 0

@dataclass(slots=True)
class MultiSiteBatchReportRow:
    """多站点批量任务汇总页中的单条任务行。"""

    task_id: str
    created_at: str
    task_type: str
    site_group: str = "全部站点"
    total_sites: int = 0
    success_rate: float = 0.0
    failed_count: int = 0
    duration_seconds: float = 0.0
    top_failure_reason: str = ""
    report_path: str = ""

@dataclass(slots=True)
class MultiSiteBatchReportSummary:
    """多站点批量任务报告汇总。"""

    report_id: str
    generated_at: str
    task_count: int = 0
    total_sites: int = 0
    success_rate: float = 0.0
    total_failures: int = 0
    avg_duration_seconds: float = 0.0
    latest_task_id: str = ""
    markdown_path: str = ""
    json_path: str = ""
    failure_reasons: list[dict[str, Any]] = field(default_factory=list)
    group_distribution: dict[str, int] = field(default_factory=dict)
    task_type_distribution: dict[str, int] = field(default_factory=dict)
    rows: list[MultiSiteBatchReportRow] = field(default_factory=list)

@dataclass(slots=True)
class MultiSiteBatchReportExportBundle:
    """多站点批量任务报告增强导出结果。"""

    bundle_dir: str
    manifest_path: str
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    zip_path: str = ""
    report_id: str = ""
    task_count: int = 0


__all__ = [
    'ProductionDashboardSnapshot',
    'MultiSiteOpsSnapshot',
    'MultiSiteRegistrySite',
    'MultiSiteSyncPreview',
    'MultiSiteSyncRecord',
    'MultiSiteSyncExportBundle',
    'MultiSiteBatchTaskItem',
    'MultiSiteBatchTaskRecord',
    'MultiSiteBatchScheduleRecord',
    'MultiSiteBatchQueueItem',
    'MultiSiteHealthSnapshotRecord',
    'MultiSiteHealthTrendPoint',
    'MultiSiteHealthTrendBundle',
    'MultiSiteBatchCalendarEntry',
    'MultiSiteTopologyNode',
    'MultiSiteTopologyEdge',
    'MultiSiteTopologySnapshot',
    'FieldAcceptanceScoreReport',
    'FieldAcceptanceScoreExportBundle',
    'MultiSiteBatchReportRow',
    'MultiSiteBatchReportSummary',
    'MultiSiteBatchReportExportBundle',
]
