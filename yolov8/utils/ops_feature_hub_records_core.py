#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclass records for ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from yolov8.utils.model_artifacts import UnifiedModelRecord


@dataclass(slots=True)
class ModelRecommendation:
    """模型智能推荐结果。"""

    record: UnifiedModelRecord | None
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    dataset_path: str = ""
    task_type: str = ""

    @property
    def has_model(self) -> bool:
        return self.record is not None

@dataclass(slots=True)
class ValidationReportBundle:
    """一次验证报告的导出文件集合。"""

    output_dir: str
    markdown_path: str
    html_path: str
    pdf_path: str
    json_path: str

@dataclass(slots=True)
class ValidationReportRecord:
    """验证报告中心的单条记录。"""

    generated_at: str
    model_path: str
    dataset_path: str
    metrics: dict[str, Any] = field(default_factory=dict)
    markdown_path: str = ""
    html_path: str = ""
    pdf_path: str = ""
    json_path: str = ""
    title: str = "模型验证报告"

@dataclass(slots=True)
class DatasetQualityRecord:
    """数据集质量排行榜记录。"""

    dataset_key: str
    image_dir: str
    label_dir: str
    checked_at: str
    score: float
    sample_count: int = 0
    label_count: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    bad_images: int = 0
    empty_labels: int = 0
    out_of_bounds_labels: int = 0
    long_tail_classes: list[str] = field(default_factory=list)
    errors: int = 0
    warnings: int = 0
    recommendations: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

@dataclass(slots=True)
class ProductionReviewReport:
    """生产运行复盘报告导出结果。"""

    output_dir: str
    markdown_path: str
    csv_path: str
    json_path: str
    event_count: int

@dataclass(slots=True)
class FieldDeliveryPackage:
    """现场交付包结果。"""

    package_dir: str
    zip_path: str
    manifest_path: str
    readme_path: str
    health_report_path: str

@dataclass(slots=True)
class ActiveLearningSample:
    """主动学习待复核样本池记录。"""

    sample_id: str
    image_path: str
    stored_image: str
    label_path: str = ""
    stored_label: str = ""
    reason: str = "待复核"
    source: str = "未知来源"
    model_path: str = ""
    dataset_path: str = ""
    confidence: float | None = None
    created_at: str = ""
    updated_at: str = ""
    status: str = "待复核"
    status_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class ModelReleaseRecord:
    """模型灰度发布与回滚记录。"""

    release_id: str
    released_at: str
    model_path: str
    previous_model_path: str = ""
    dataset_path: str = ""
    operator: str = ""
    note: str = ""
    stage: str = "灰度发布"
    approval_status: str = "已审批"
    approved_by: str = ""
    approved_at: str = ""
    release_signature: str = ""
    rolled_back: bool = False
    rolled_back_at: str = ""
    rollback_operator: str = ""
    rollback_note: str = ""
    rollback_reason: str = ""

@dataclass(slots=True)
class DatasetVersionSnapshot:
    """数据集版本快照。"""

    snapshot_id: str
    dataset_key: str
    dataset_name: str
    image_dir: str
    label_dir: str
    created_at: str
    score: float
    sample_count: int = 0
    label_count: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    bad_images: int = 0
    empty_labels: int = 0
    out_of_bounds_labels: int = 0
    long_tail_classes: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    source_quality_checked_at: str = ""

@dataclass(slots=True)
class DatasetVersionDiff:
    """两次数据集快照的差异摘要。"""

    dataset_name: str
    current_snapshot_id: str
    previous_snapshot_id: str = ""
    current_created_at: str = ""
    previous_created_at: str = ""
    score_delta: float = 0.0
    sample_delta: int = 0
    label_delta: int = 0
    bad_images_delta: int = 0
    empty_labels_delta: int = 0
    out_of_bounds_delta: int = 0
    class_distribution_delta: dict[str, int] = field(default_factory=dict)
    added_long_tail: list[str] = field(default_factory=list)
    resolved_long_tail: list[str] = field(default_factory=list)

@dataclass(slots=True)
class TrainingScheduleRecord:
    """训练/验证任务排程记录。"""

    schedule_id: str
    task_type: str
    dataset_path: str
    model_path: str = ""
    hour: int = 2
    enabled: bool = True
    created_at: str = ""
    last_run_at: str = ""
    next_run_at: str = ""
    last_status: str = "待执行"
    note: str = ""

@dataclass(slots=True)
class AlertTicketRecord:
    """告警处置工单记录。"""

    ticket_id: str
    alert_id: str
    created_at: str
    updated_at: str
    rule_name: str = ""
    camera_id: str = ""
    category: str = ""
    severity: str = "中"
    status: str = "待处理"
    assignee: str = ""
    is_false_positive: bool = False
    review_report_path: str = ""
    screenshot_path: str = ""
    clip_path: str = ""
    note: str = ""
    source_type: str = ""
    source_ref_id: str = ""
    template_name: str = ""
    sla_due_at: str = ""
    sla_status: str = ""
    reminder_count: int = 0
    last_reminded_at: str = ""
    escalation_level: int = 0
    escalated_at: str = ""

@dataclass(slots=True)
class CameraInferencePolicy:
    """摄像头级推理策略。"""

    camera_id: str
    camera_label: str
    source: str = ""
    model_path: str = ""
    confidence: float = 0.25
    roi: str = ""
    alert_rule: str = ""
    enabled: bool = True
    updated_at: str = ""

@dataclass(slots=True)
class DeploymentUpgradeCheck:
    """现场部署升级助手输出。"""

    check_id: str
    checked_at: str
    package_dir: str
    manifest_path: str = ""
    package_model: str = ""
    current_default_model: str = ""
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    config_diff: list[str] = field(default_factory=list)
    is_ready: bool = False
    report_path: str = ""

@dataclass(slots=True)
class StabilityInspectionRecord:
    """长时间稳定性巡检记录。"""

    checked_at: str
    uptime_s: float = 0.0
    memory_mb: float = 0.0
    cpu_percent: float = 0.0
    gpu_summary: str = ""
    gpu_memory_pct: float | None = None
    gpu_temperature_c: float | None = None
    gpu_provider: str = "unavailable"
    gpu_memory_scope: str = "unavailable"
    thermal_state: str = "unavailable"
    inference_memory_alert_active: bool = False
    inference_degraded: bool = False
    inference_pressure_episode_id: str = ""
    inference_cleanup_count: int = 0
    inference_cleanup_attempt_count: int = 0
    fps: float = 0.0
    thread_count: int = 0
    error_count: int = 0
    warnings: list[str] = field(default_factory=list)
    report_path: str = ""

@dataclass(slots=True)
class StabilitySampleRecord:
    """长期稳定性后台采样记录。"""

    sampled_at: str
    uptime_s: float = 0.0
    memory_mb: float = 0.0
    cpu_percent: float = 0.0
    gpu_summary: str = ""
    gpu_memory_pct: float | None = None
    gpu_temperature_c: float | None = None
    gpu_provider: str = "unavailable"
    gpu_memory_scope: str = "unavailable"
    thermal_state: str = "unavailable"
    inference_memory_alert_active: bool = False
    inference_degraded: bool = False
    inference_pressure_episode_id: str = ""
    inference_cleanup_count: int = 0
    inference_cleanup_attempt_count: int = 0
    fps: float = 0.0
    thread_count: int = 0
    error_count: int = 0
    warnings: list[str] = field(default_factory=list)

@dataclass(slots=True)
class StabilityPeriodReport:
    """稳定性日报/周报记录。"""

    report_id: str
    period: str
    generated_at: str
    start_at: str
    end_at: str
    sample_count: int = 0
    avg_memory_mb: float = 0.0
    avg_fps: float = 0.0
    avg_gpu_memory_pct: float = 0.0
    max_gpu_temperature_c: float = 0.0
    pressure_sample_count: int = 0
    degraded_sample_count: int = 0
    cleanup_success_count: int = 0
    cleanup_attempt_count: int = 0
    gpu_providers: list[str] = field(default_factory=list)
    max_error_count: int = 0
    report_path: str = ""

@dataclass(slots=True)
class ResourceGuardResult:
    """训练/验证资源保护检查结果。"""

    checked_at: str
    allowed: bool = True
    disk_free_gb: float = 0.0
    cuda_available: bool = False
    gpu_free_mb: float = 0.0
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class SiteBackupRecord:
    """站点级配置备份记录。"""

    backup_id: str
    created_at: str
    backup_dir: str
    zip_path: str = ""
    config_path: str = ""
    weights_dir: str = ""
    ops_files: list[str] = field(default_factory=list)
    manifest_path: str = ""
    signature: str = ""
    file_count: int = 0
    total_bytes: int = 0
    integrity_ok: bool = True
    note: str = ""

@dataclass(slots=True)
class SiteBackupPreview:
    """站点备份恢复预览。"""

    backup_id: str
    backup_dir: str
    signature: str = ""
    integrity_ok: bool = False
    available_modules: list[str] = field(default_factory=list)
    restorable_items: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

@dataclass(slots=True)
class DatasetGovernanceTask:
    """数据闭环自动治理任务。"""

    task_id: str
    dataset_key: str
    dataset_name: str
    task_type: str
    priority: str
    status: str = "待处理"
    created_at: str = ""
    updated_at: str = ""
    suggestion: str = ""
    source_metric: str = ""

@dataclass(slots=True)
class ResourceQueueItem:
    """资源不足时延后执行的训练/验证任务。"""

    queue_id: str
    task_type: str
    created_at: str
    updated_at: str
    status: str = "等待资源"
    payload: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    last_issue: str = ""
    last_result: str = ""

@dataclass(slots=True)
class ProductionAuditReport:
    """生产审计报告导出结果。"""

    report_id: str
    generated_at: str
    markdown_path: str
    json_path: str
    event_count: int = 0

@dataclass(slots=True)
class GuiLocalizationIssue:
    """GUI 中文化自动巡检发现的疑似普通英文文案。"""

    file_path: str
    line_no: int
    text: str
    english_terms: list[str] = field(default_factory=list)
    suggestion: str = ""
    severity: str = "提醒"

@dataclass(slots=True)
class GuiLocalizationReport:
    """GUI 中文化自动巡检报告。"""

    report_id: str
    generated_at: str
    markdown_path: str
    json_path: str
    total_files: int = 0
    total_strings: int = 0
    issue_count: int = 0
    allowed_technical_terms: list[str] = field(default_factory=list)
    issues: list[GuiLocalizationIssue] = field(default_factory=list)

@dataclass(slots=True)
class GuiLocalizationFixCandidate:
    """GUI 中文化自动修复候选项。"""

    candidate_id: str
    file_path: str
    line_no: int
    source_text: str
    suggested_text: str
    english_terms: list[str] = field(default_factory=list)
    confidence: float = 0.0
    applied: bool = False
    selected: bool = False

@dataclass(slots=True)
class AlertReplaySimulationReport:
    """告警规则历史仿真回放报告。"""

    report_id: str
    generated_at: str
    markdown_path: str
    json_path: str
    frame_count: int = 0
    rule_count: int = 0
    hit_count: int = 0
    missed_count: int = 0
    possible_false_positive_count: int = 0
    conflict_count: int = 0
    filter_summary: str = ""
    selected_filters: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)

@dataclass(slots=True)
class CameraHealthRecord:
    """摄像头健康评分与自动降级结果。"""

    camera_id: str
    camera_label: str
    checked_at: str
    score: float
    status: str
    fps: float = 0.0
    online: bool = True
    policy_enabled: bool = True
    drop_count: int = 0
    error_count: int = 0
    degrade_action: str = ""
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class CameraHealthPeriodReport:
    """摄像头健康历史日报/周报。"""

    report_id: str
    period: str
    generated_at: str
    start_at: str
    end_at: str
    markdown_path: str
    json_path: str
    snapshot_count: int = 0
    camera_count: int = 0
    average_fps: float = 0.0
    total_drop_count: int = 0
    offline_event_count: int = 0
    degrade_action_count: int = 0

@dataclass(slots=True)
class CameraHealthHistoryBucket:
    """摄像头健康历史中心的周期聚合结果。"""

    bucket_label: str
    start_at: str
    end_at: str
    sample_count: int = 0
    camera_count: int = 0
    average_score: float = 0.0
    average_fps: float = 0.0
    drop_count: int = 0
    offline_count: int = 0
    degrade_action_count: int = 0

@dataclass(slots=True)
class FieldAcceptanceReport:
    """现场运行一页交付验收报告。"""

    report_id: str
    generated_at: str
    markdown_path: str
    json_path: str
    summary: str
    health_failures: int = 0
    camera_count: int = 0
    alert_rule_count: int = 0
    backup_count: int = 0
    html_path: str = ""
    pdf_path: str = ""
    note: str = ""
    signature_status: str = "待签字"
    signed_by: str = ""
    signed_at: str = ""
    archived: bool = False
    archived_at: str = ""
    archive_dir: str = ""

@dataclass(slots=True)
class AcceptanceReportExportBundle:
    """验收报告批量导出结果。"""

    bundle_dir: str
    manifest_path: str
    zip_path: str = ""
    report_count: int = 0

@dataclass(slots=True)
class GateCheckResult:
    """高风险动作执行前的门禁检查结果。"""

    check_id: str
    action_type: str
    checked_at: str
    allowed: bool
    summary: str
    report_path: str = ""
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


__all__ = [
    'ModelRecommendation',
    'ValidationReportBundle',
    'ValidationReportRecord',
    'DatasetQualityRecord',
    'ProductionReviewReport',
    'FieldDeliveryPackage',
    'ActiveLearningSample',
    'ModelReleaseRecord',
    'DatasetVersionSnapshot',
    'DatasetVersionDiff',
    'TrainingScheduleRecord',
    'AlertTicketRecord',
    'CameraInferencePolicy',
    'DeploymentUpgradeCheck',
    'StabilityInspectionRecord',
    'StabilitySampleRecord',
    'StabilityPeriodReport',
    'ResourceGuardResult',
    'SiteBackupRecord',
    'SiteBackupPreview',
    'DatasetGovernanceTask',
    'ResourceQueueItem',
    'ProductionAuditReport',
    'GuiLocalizationIssue',
    'GuiLocalizationReport',
    'GuiLocalizationFixCandidate',
    'AlertReplaySimulationReport',
    'CameraHealthRecord',
    'CameraHealthPeriodReport',
    'CameraHealthHistoryBucket',
    'FieldAcceptanceReport',
    'AcceptanceReportExportBundle',
    'GateCheckResult',
]
