#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclass records for ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class OpsPolicyRule:
    """运维自动策略编排规则。"""

    rule_id: str
    name: str
    description: str = ""
    enabled: bool = True
    min_signal_count: int = 2
    signal_sources: list[str] = field(default_factory=list)
    min_priority: int = 2
    health_consecutive: int = 2
    batch_failed_threshold: int = 1
    observation_keywords: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    cooldown_minutes: int = 60
    created_at: str = ""
    updated_at: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsPolicyExecutionRecord:
    """运维自动策略编排执行记录。"""

    execution_id: str
    executed_at: str
    rule_id: str
    rule_name: str
    status: str = "已执行"
    severity: str = "提醒"
    site_id: str = ""
    site_name: str = ""
    group_name: str = ""
    matched_signal_count: int = 0
    matched_sources: list[dict[str, Any]] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    dry_run: bool = False

@dataclass(slots=True)
class OpsPolicyScheduleRecord:
    """运维自动策略编排自动运行排程。"""

    schedule_id: str
    created_at: str
    updated_at: str
    enabled: bool = True
    interval_minutes: int = 30
    rule_ids: list[str] = field(default_factory=list)
    dry_run: bool = False
    last_run_at: str = ""
    next_run_at: str = ""
    last_status: str = "待执行"
    last_execution_ids: list[str] = field(default_factory=list)
    produced_count: int = 0
    failure_count: int = 0
    retry_count: int = 0
    max_retries: int = 2
    backoff_minutes: int = 5
    next_retry_at: str = ""
    last_error: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsPolicySimulationRecord:
    """策略命中模拟记录。"""

    simulation_id: str
    generated_at: str
    rule_id: str
    rule_name: str
    site_id: str = ""
    site_name: str = ""
    severity: str = "提醒"
    would_trigger: bool = False
    cooldown_blocked: bool = False
    matched_signal_count: int = 0
    matched_sources: list[dict[str, Any]] = field(default_factory=list)
    action_preview: list[str] = field(default_factory=list)
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyRollbackRecord:
    """策略动作回滚或恢复记录。"""

    rollback_id: str
    rolled_back_at: str
    rollback_type: str
    execution_id: str = ""
    site_id: str = ""
    site_name: str = ""
    status: str = "已记录"
    affected_site_ids: list[str] = field(default_factory=list)
    action_results: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsPolicyTrendSnapshot:
    """策略编排执行趋势看板数据。"""

    generated_at: str
    days: int = 7
    total_runs: int = 0
    executed_count: int = 0
    dry_run_count: int = 0
    high_risk_count: int = 0
    rollback_count: int = 0
    active_paused_site_count: int = 0
    schedule_count: int = 0
    next_run_at: str = ""
    daily_rows: list[dict[str, Any]] = field(default_factory=list)
    rule_rows: list[dict[str, Any]] = field(default_factory=list)
    site_rows: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyDigestReport:
    """策略命中日报/周报记录。"""

    report_id: str
    generated_at: str
    period_type: str
    period_label: str
    start_at: str
    end_at: str
    total_runs: int = 0
    executed_count: int = 0
    dry_run_count: int = 0
    high_risk_count: int = 0
    action_total: int = 0
    failed_action_count: int = 0
    rollback_count: int = 0
    retry_failure_count: int = 0
    estimated_manual_minutes_saved: int = 0
    estimated_risk_reduction: float = 0.0
    markdown_path: str = ""
    html_path: str = ""
    json_path: str = ""
    schedule_id: str = ""
    auto_delivered: bool = False
    delivered_at: str = ""
    delivery_template_id: str = ""
    delivery_template_name: str = ""
    delivery_site_group: str = ""
    delivery_site_ids: list[str] = field(default_factory=list)
    delivery_site_names: list[str] = field(default_factory=list)
    delivery_message_types: list[str] = field(default_factory=list)
    delivered_message_count: int = 0
    summary_items: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyDigestScheduleRecord:
    """策略日报/周报自动排程记录。"""

    schedule_id: str
    created_at: str
    updated_at: str
    period_type: str
    weekday: int = 0
    hour: int = 9
    minute: int = 0
    enabled: bool = True
    auto_deliver: bool = True
    delivery_template_id: str = ""
    delivery_template_name: str = ""
    delivery_site_group: str = ""
    delivery_site_ids: list[str] = field(default_factory=list)
    delivery_site_names: list[str] = field(default_factory=list)
    delivery_message_types: list[str] = field(default_factory=list)
    last_run_at: str = ""
    next_run_at: str = ""
    last_report_id: str = ""
    last_status: str = "待执行"
    last_delivery_status: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsPolicyDigestDeliveryTemplate:
    """策略日报/周报自动投递对象模板。"""

    template_id: str
    name: str
    created_at: str
    updated_at: str
    delivery_scope: str = "all"
    site_group: str = ""
    delivery_site_ids: list[str] = field(default_factory=list)
    delivery_site_names: list[str] = field(default_factory=list)
    delivery_message_types: list[str] = field(default_factory=lambda: ["overview"])
    enabled: bool = True
    builtin: bool = False
    note: str = ""

@dataclass(slots=True)
class OpsPolicyDigestTemplateEffectRow:
    """策略投递模板效果追踪行。"""

    template_id: str
    template_name: str
    delivery_scope: str = "all"
    site_group: str = ""
    message_types: list[str] = field(default_factory=list)
    delivered_7d: int = 0
    delivered_30d: int = 0
    converted_7d: int = 0
    converted_30d: int = 0
    read_7d: int = 0
    read_30d: int = 0
    ignored_30d: int = 0
    pending_30d: int = 0
    last_delivered_at: str = ""
    score: float = 0.0
    suggestion: str = ""

@dataclass(slots=True)
class OpsPolicyConflictIssue:
    """运维规则冲突检测问题。"""

    issue_id: str
    detected_at: str
    severity: str
    category: str
    target: str
    summary: str
    suggestions: list[str] = field(default_factory=list)
    related_ids: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyInspectionDrillReport:
    """一键巡检演练报告。"""

    drill_id: str
    generated_at: str
    schedule_count: int = 0
    due_schedule_count: int = 0
    simulation_count: int = 0
    would_trigger_count: int = 0
    digest_schedule_count: int = 0
    expected_digest_count: int = 0
    expected_message_count: int = 0
    conflict_count: int = 0
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class FieldDeliveryWizardReport:
    """现场交付向导报告。"""

    wizard_id: str
    generated_at: str
    total_steps: int = 0
    ready_steps: int = 0
    blocked_steps: int = 0
    score: float = 0.0
    grade: str = "待补齐"
    steps: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    markdown_path: str = ""
    html_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsPolicyEffectLeaderboardRow:
    """策略效果排行榜行。"""

    scope_type: str
    scope_id: str
    scope_name: str
    total_runs: int = 0
    hit_rate: float = 0.0
    failure_rate: float = 0.0
    estimated_manual_minutes_saved: int = 0
    rollback_count: int = 0
    high_risk_count: int = 0
    last_run_at: str = ""
    recent_7d_runs: int = 0
    recent_30d_runs: int = 0
    hit_rate_7d: float = 0.0
    hit_rate_30d: float = 0.0
    failure_rate_7d: float = 0.0
    failure_rate_30d: float = 0.0
    estimated_manual_minutes_saved_7d: int = 0
    estimated_manual_minutes_saved_30d: int = 0
    rollback_count_7d: int = 0
    rollback_count_30d: int = 0
    manual_minutes_delta: int = 0
    hit_rate_delta: float = 0.0
    failure_rate_delta: float = 0.0

@dataclass(slots=True)
class OpsPolicyApprovalPreviewRecord:
    """策略动作审批前预演记录。"""

    preview_id: str
    generated_at: str
    rule_id: str
    rule_name: str
    site_id: str = ""
    site_name: str = ""
    severity: str = "提醒"
    would_trigger: bool = False
    approval_required: bool = False
    cooldown_blocked: bool = False
    matched_signal_count: int = 0
    action_preview: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    matched_sources: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    suggestions: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyApprovalRecord:
    """策略预演转审批闭环记录。"""

    approval_id: str
    created_at: str
    updated_at: str
    preview_id: str
    rule_id: str
    rule_name: str
    site_id: str = ""
    site_name: str = ""
    status: str = "待审批"
    note: str = ""
    conclusion: str = ""
    summary: str = ""
    blockers: list[str] = field(default_factory=list)
    action_preview: list[str] = field(default_factory=list)
    matched_signal_count: int = 0
    preview_path: str = ""
    report_path: str = ""
    approved_by: str = ""
    approved_at: str = ""
    rejected_by: str = ""
    rejected_at: str = ""
    rejection_reason: str = ""
    executed_at: str = ""
    execution_id: str = ""
    execution_report_path: str = ""
    execution_summary: str = ""
    decision_log: list[str] = field(default_factory=list)

@dataclass(slots=True)
class OpsPolicyImpactAnalysis:
    """策略编排影响分析，估算风险、告警和人工操作改善。"""

    analysis_id: str
    generated_at: str
    days: int = 30
    total_runs: int = 0
    executed_count: int = 0
    dry_run_count: int = 0
    high_risk_handled: int = 0
    unique_site_count: int = 0
    matched_signal_total: int = 0
    ticket_count: int = 0
    inspection_count: int = 0
    sync_pause_count: int = 0
    reminder_count: int = 0
    weekly_note_count: int = 0
    failed_action_count: int = 0
    rollback_count: int = 0
    estimated_manual_minutes_saved: int = 0
    estimated_risk_reduction: float = 0.0
    action_rows: list[dict[str, Any]] = field(default_factory=list)
    rule_rows: list[dict[str, Any]] = field(default_factory=list)
    site_rows: list[dict[str, Any]] = field(default_factory=list)
    markdown_path: str = ""
    html_path: str = ""
    json_path: str = ""
    suggestions: list[str] = field(default_factory=list)


__all__ = [
    'OpsPolicyRule',
    'OpsPolicyExecutionRecord',
    'OpsPolicyScheduleRecord',
    'OpsPolicySimulationRecord',
    'OpsPolicyRollbackRecord',
    'OpsPolicyTrendSnapshot',
    'OpsPolicyDigestReport',
    'OpsPolicyDigestScheduleRecord',
    'OpsPolicyDigestDeliveryTemplate',
    'OpsPolicyDigestTemplateEffectRow',
    'OpsPolicyConflictIssue',
    'OpsPolicyInspectionDrillReport',
    'FieldDeliveryWizardReport',
    'OpsPolicyEffectLeaderboardRow',
    'OpsPolicyApprovalPreviewRecord',
    'OpsPolicyApprovalRecord',
    'OpsPolicyImpactAnalysis',
]
