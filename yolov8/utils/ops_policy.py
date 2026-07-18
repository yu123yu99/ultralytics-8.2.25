"""运维策略领域模块。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_operator import resolve_ops_operator
from yolov8.utils.ops_policy_metrics import (
    _estimate_ops_policy_action_manual_minutes,
    _next_ops_policy_digest_schedule_run,
    _ops_policy_action_metrics,
    _ops_policy_estimated_risk_reduction,
)
from yolov8.utils.ops_policy_reporting import (
    _build_ops_policy_digest_inbox_payloads,
    _find_ops_policy_digest_delivery_template,
    _write_ops_policy_approval_report,
)
from yolov8.utils.ops_policy_storage import (
    _clear_ops_policy_sync_pause_marker,
    _list_policy_records,
    _policy_path,
    _read_policy_rows,
    _recent_ops_policy_cooldown_hit,
    _record_ops_policy_rollback,
    _run_ops_policy_orchestration_entry,
    _write_policy_rows,
)
from yolov8.utils.ops_policy_orchestration import (
    _build_ops_policy_trend_snapshot_impl,
    _list_ops_policy_orchestration_runs_impl,
    _list_ops_policy_rollbacks_impl,
    _list_ops_policy_rules_impl,
    _list_ops_policy_schedules_impl,
    _list_ops_policy_simulations_impl,
    _release_ops_policy_sync_pause_impl,
    _rollback_ops_policy_execution_impl,
    _run_due_ops_policy_schedules_impl,
    _run_ops_policy_orchestration_impl,
    _save_ops_policy_rules_impl,
    _save_ops_policy_schedule_impl,
    _simulate_ops_policy_orchestration_impl,
    _upsert_ops_policy_rule_impl,
)
from yolov8.utils.ops_policy_digest import (
    _build_ops_policy_digest_template_effects_impl,
    _copy_ops_policy_digest_delivery_template_impl,
    _delete_ops_policy_digest_delivery_template_impl,
    _generate_ops_policy_hit_digest_report_impl,
    _list_ops_policy_digest_delivery_templates_impl,
    _list_ops_policy_digest_reports_impl,
    _query_ops_policy_digest_delivery_templates_impl,
    _resolve_ops_policy_digest_delivery_template_impl,
    _save_ops_policy_digest_delivery_template_impl,
    _set_ops_policy_digest_delivery_template_enabled_impl,
)
from yolov8.utils.ops_policy_delivery import (
    _build_ops_policy_effect_leaderboard_impl,
    _detect_ops_policy_conflicts_impl,
    _list_field_delivery_wizard_reports_impl,
    _list_ops_policy_digest_schedules_impl,
    _list_ops_policy_inspection_drills_impl,
    _run_due_ops_policy_digest_schedules_impl,
    _run_field_delivery_wizard_impl,
    _run_ops_policy_inspection_drill_impl,
    _save_ops_policy_digest_schedule_impl,
)
from yolov8.utils.ops_policy_approval import (
    _approve_ops_policy_approval_impl,
    _build_ops_policy_impact_analysis_impl,
    _create_ops_policy_approval_from_preview_impl,
    _list_ops_policy_approval_previews_impl,
    _list_ops_policy_approvals_impl,
    _list_ops_policy_impact_analyses_impl,
    _preview_ops_policy_actions_for_approval_impl,
    _reject_ops_policy_approval_impl,
)
from yolov8.utils.ops_policy_runtime import (
    _collect_ops_policy_signals,
    _execute_ops_policy_actions,
    _list_policy_camera_inference_policies,
    _list_policy_field_acceptance_reports,
    _list_policy_field_acceptance_score_reports,
    _list_policy_inbox_messages,
    _list_policy_registry_groups,
    _list_policy_registry_sites,
    _list_policy_site_backup_records,
    _list_policy_unified_models,
    _match_ops_policy_rule,
    _ops_policy_signal_source_matches,
    _save_policy_registry_sites,
    _sync_ops_policy_inbox,
)
from yolov8.utils.ops_feature_hub import (
    FieldDeliveryWizardReport,
    OpsPolicyApprovalPreviewRecord,
    OpsPolicyApprovalRecord,
    OpsPolicyConflictIssue,
    OpsPolicyDigestDeliveryTemplate,
    OpsPolicyDigestReport,
    OpsPolicyDigestScheduleRecord,
    OpsPolicyDigestTemplateEffectRow,
    OpsPolicyEffectLeaderboardRow,
    OpsPolicyExecutionRecord,
    OpsPolicyImpactAnalysis,
    OpsPolicyInspectionDrillReport,
    OpsPolicyRollbackRecord,
    OpsPolicyRule,
    OpsPolicyScheduleRecord,
    OpsPolicySimulationRecord,
    OpsPolicyTrendSnapshot,
)


def list_ops_policy_rules(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[OpsPolicyRule]:
    return _list_ops_policy_rules_impl(project_root=project_root, enabled_only=enabled_only)


def save_ops_policy_rules(
    rules: list[OpsPolicyRule | dict[str, Any]],
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyRule]:
    return _save_ops_policy_rules_impl(rules, project_root=project_root)


def upsert_ops_policy_rule(
    rule: OpsPolicyRule | dict[str, Any],
    *,
    project_root: str | Path | None = None,
) -> OpsPolicyRule:
    return _upsert_ops_policy_rule_impl(rule, project_root=project_root)


def list_ops_policy_orchestration_runs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyExecutionRecord]:
    return _list_ops_policy_orchestration_runs_impl(project_root=project_root, limit=limit)


def run_ops_policy_orchestration(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    site_ids: list[str] | tuple[str, ...] | None = None,
    dry_run: bool = False,
) -> list[OpsPolicyExecutionRecord]:
    return _run_ops_policy_orchestration_impl(
        project_root=project_root,
        rule_ids=rule_ids,
        site_ids=site_ids,
        dry_run=dry_run,
    )


def save_ops_policy_schedule(
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "ops_policy_schedule_default",
    enabled: bool = True,
    interval_minutes: int = 30,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    dry_run: bool = False,
    max_retries: int | None = None,
    backoff_minutes: int | None = None,
    note: str = "",
    now: datetime | None = None,
) -> OpsPolicyScheduleRecord:
    return _save_ops_policy_schedule_impl(
        project_root=project_root,
        schedule_id=schedule_id,
        enabled=enabled,
        interval_minutes=interval_minutes,
        rule_ids=rule_ids,
        dry_run=dry_run,
        max_retries=max_retries,
        backoff_minutes=backoff_minutes,
        note=note,
        now=now,
    )


def list_ops_policy_schedules(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyScheduleRecord]:
    return _list_ops_policy_schedules_impl(project_root=project_root)


def run_due_ops_policy_schedules(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPolicyScheduleRecord]:
    return _run_due_ops_policy_schedules_impl(project_root=project_root, now=now)


def simulate_ops_policy_orchestration(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    persist: bool = True,
) -> list[OpsPolicySimulationRecord]:
    return _simulate_ops_policy_orchestration_impl(
        project_root=project_root,
        rule_ids=rule_ids,
        persist=persist,
    )


def list_ops_policy_simulations(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicySimulationRecord]:
    return _list_ops_policy_simulations_impl(project_root=project_root, limit=limit)


def release_ops_policy_sync_pause(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    note: str = "",
) -> OpsPolicyRollbackRecord:
    return _release_ops_policy_sync_pause_impl(project_root=project_root, site_id=site_id, note=note)


def rollback_ops_policy_execution(
    execution_id: str,
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> OpsPolicyRollbackRecord:
    return _rollback_ops_policy_execution_impl(execution_id, project_root=project_root, note=note)


def list_ops_policy_rollbacks(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyRollbackRecord]:
    return _list_ops_policy_rollbacks_impl(project_root=project_root, limit=limit)


def build_ops_policy_trend_snapshot(
    *,
    project_root: str | Path | None = None,
    days: int = 7,
    now: datetime | None = None,
) -> OpsPolicyTrendSnapshot:
    return _build_ops_policy_trend_snapshot_impl(project_root=project_root, days=days, now=now)


def list_ops_policy_digest_delivery_templates(
    *,
    project_root: str | Path | None = None,
    include_builtin: bool = True,
    enabled_only: bool = True,
) -> list[OpsPolicyDigestDeliveryTemplate]:
    return _list_ops_policy_digest_delivery_templates_impl(
        project_root=project_root,
        include_builtin=include_builtin,
        enabled_only=enabled_only,
    )


def query_ops_policy_digest_delivery_templates(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    site_group: str = "",
    message_type: str = "",
    include_builtin: bool = True,
    enabled_only: bool = False,
) -> list[OpsPolicyDigestDeliveryTemplate]:
    return _query_ops_policy_digest_delivery_templates_impl(
        project_root=project_root,
        keyword=keyword,
        site_group=site_group,
        message_type=message_type,
        include_builtin=include_builtin,
        enabled_only=enabled_only,
    )


def copy_ops_policy_digest_delivery_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    new_name: str = "",
    note: str = "",
) -> OpsPolicyDigestDeliveryTemplate:
    return _copy_ops_policy_digest_delivery_template_impl(
        template_id,
        project_root=project_root,
        new_name=new_name,
        note=note,
    )


def set_ops_policy_digest_delivery_template_enabled(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    enabled: bool = True,
) -> OpsPolicyDigestDeliveryTemplate:
    return _set_ops_policy_digest_delivery_template_enabled_impl(
        template_id,
        project_root=project_root,
        enabled=enabled,
    )


def delete_ops_policy_digest_delivery_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    return _delete_ops_policy_digest_delivery_template_impl(template_id, project_root=project_root)


def save_ops_policy_digest_delivery_template(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    name: str = "",
    delivery_scope: str = "all",
    site_group: str = "",
    delivery_site_ids: list[str] | tuple[str, ...] | None = None,
    delivery_message_types: list[str] | tuple[str, ...] | None = None,
    enabled: bool = True,
    note: str = "",
) -> OpsPolicyDigestDeliveryTemplate:
    return _save_ops_policy_digest_delivery_template_impl(
        project_root=project_root,
        template_id=template_id,
        name=name,
        delivery_scope=delivery_scope,
        site_group=site_group,
        delivery_site_ids=delivery_site_ids,
        delivery_message_types=delivery_message_types,
        enabled=enabled,
        note=note,
    )


def resolve_ops_policy_digest_delivery_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsPolicyDigestDeliveryTemplate | None:
    return _resolve_ops_policy_digest_delivery_template_impl(template_id, project_root=project_root)


def generate_ops_policy_hit_digest_report(
    *,
    project_root: str | Path | None = None,
    period_type: str = "daily",
    anchor_time: datetime | None = None,
    schedule_id: str = "",
    auto_delivered: bool = False,
    delivered_at: str = "",
    delivery_template_id: str | None = None,
    delivery_template_name: str = "",
    delivery_site_group: str | None = None,
    delivery_site_ids: list[str] | tuple[str, ...] | None = None,
    delivery_message_types: list[str] | tuple[str, ...] | None = None,
) -> OpsPolicyDigestReport:
    return _generate_ops_policy_hit_digest_report_impl(
        project_root=project_root,
        period_type=period_type,
        anchor_time=anchor_time,
        schedule_id=schedule_id,
        auto_delivered=auto_delivered,
        delivered_at=delivered_at,
        delivery_template_id=delivery_template_id,
        delivery_template_name=delivery_template_name,
        delivery_site_group=delivery_site_group,
        delivery_site_ids=delivery_site_ids,
        delivery_message_types=delivery_message_types,
    )


def list_ops_policy_digest_reports(
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    limit: int | None = None,
) -> list[OpsPolicyDigestReport]:
    return _list_ops_policy_digest_reports_impl(project_root=project_root, period_type=period_type, limit=limit)


def build_ops_policy_digest_template_effects(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    limit: int | None = None,
) -> list[OpsPolicyDigestTemplateEffectRow]:
    return _build_ops_policy_digest_template_effects_impl(project_root=project_root, now=now, limit=limit)


def detect_ops_policy_conflicts(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyConflictIssue]:
    return _detect_ops_policy_conflicts_impl(project_root=project_root)


def run_ops_policy_inspection_drill(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    persist: bool = True,
) -> OpsPolicyInspectionDrillReport:
    return _run_ops_policy_inspection_drill_impl(project_root=project_root, now=now, persist=persist)


def list_ops_policy_inspection_drills(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyInspectionDrillReport]:
    return _list_ops_policy_inspection_drills_impl(project_root=project_root, limit=limit)


def run_field_delivery_wizard(
    *,
    project_root: str | Path | None = None,
    persist: bool = True,
) -> FieldDeliveryWizardReport:
    return _run_field_delivery_wizard_impl(project_root=project_root, persist=persist)


def list_field_delivery_wizard_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[FieldDeliveryWizardReport]:
    return _list_field_delivery_wizard_reports_impl(project_root=project_root, limit=limit)


def save_ops_policy_digest_schedule(
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "",
    period_type: str = "daily",
    weekday: int = 0,
    hour: int = 9,
    minute: int = 0,
    enabled: bool = True,
    auto_deliver: bool = True,
    delivery_template_id: str | None = None,
    delivery_site_group: str | None = None,
    delivery_site_ids: list[str] | tuple[str, ...] | None = None,
    delivery_message_types: list[str] | tuple[str, ...] | None = None,
    note: str = "",
    now: datetime | None = None,
) -> OpsPolicyDigestScheduleRecord:
    return _save_ops_policy_digest_schedule_impl(
        project_root=project_root,
        schedule_id=schedule_id,
        period_type=period_type,
        weekday=weekday,
        hour=hour,
        minute=minute,
        enabled=enabled,
        auto_deliver=auto_deliver,
        delivery_template_id=delivery_template_id,
        delivery_site_group=delivery_site_group,
        delivery_site_ids=delivery_site_ids,
        delivery_message_types=delivery_message_types,
        note=note,
        now=now,
    )


def list_ops_policy_digest_schedules(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyDigestScheduleRecord]:
    return _list_ops_policy_digest_schedules_impl(project_root=project_root)


def run_due_ops_policy_digest_schedules(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPolicyDigestReport]:
    return _run_due_ops_policy_digest_schedules_impl(project_root=project_root, now=now)


def build_ops_policy_effect_leaderboard(
    *,
    project_root: str | Path | None = None,
    days: int = 7,
    group_by: str = "rule",
    now: datetime | None = None,
    limit: int | None = None,
) -> list[OpsPolicyEffectLeaderboardRow]:
    return _build_ops_policy_effect_leaderboard_impl(
        project_root=project_root,
        days=days,
        group_by=group_by,
        now=now,
        limit=limit,
    )


def create_ops_policy_approval_from_preview(
    preview_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    conclusion: str = "",
) -> OpsPolicyApprovalRecord:
    return _create_ops_policy_approval_from_preview_impl(
        preview_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        note=note,
        conclusion=conclusion,
    )


def list_ops_policy_approvals(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    limit: int | None = None,
) -> list[OpsPolicyApprovalRecord]:
    return _list_ops_policy_approvals_impl(project_root=project_root, status=status, limit=limit)


def approve_ops_policy_approval(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    conclusion: str = "",
) -> OpsPolicyApprovalRecord:
    return _approve_ops_policy_approval_impl(
        approval_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        note=note,
        conclusion=conclusion,
    )


def reject_ops_policy_approval(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    reason: str = "",
) -> OpsPolicyApprovalRecord:
    return _reject_ops_policy_approval_impl(
        approval_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        reason=reason,
    )


def preview_ops_policy_actions_for_approval(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
) -> list[OpsPolicyApprovalPreviewRecord]:
    return _preview_ops_policy_actions_for_approval_impl(project_root=project_root, rule_ids=rule_ids)


def list_ops_policy_approval_previews(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyApprovalPreviewRecord]:
    return _list_ops_policy_approval_previews_impl(project_root=project_root, limit=limit)


def build_ops_policy_impact_analysis(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
    now: datetime | None = None,
    persist: bool = True,
) -> OpsPolicyImpactAnalysis:
    return _build_ops_policy_impact_analysis_impl(project_root=project_root, days=days, now=now, persist=persist)


def list_ops_policy_impact_analyses(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyImpactAnalysis]:
    return _list_ops_policy_impact_analyses_impl(project_root=project_root, limit=limit)


__all__ = [
    "OpsPolicyApprovalPreviewRecord",
    "OpsPolicyApprovalRecord",
    "OpsPolicyConflictIssue",
    "OpsPolicyDigestDeliveryTemplate",
    "OpsPolicyDigestReport",
    "OpsPolicyDigestScheduleRecord",
    "OpsPolicyDigestTemplateEffectRow",
    "OpsPolicyEffectLeaderboardRow",
    "OpsPolicyExecutionRecord",
    "OpsPolicyImpactAnalysis",
    "OpsPolicyInspectionDrillReport",
    "OpsPolicyRollbackRecord",
    "OpsPolicyRule",
    "OpsPolicyScheduleRecord",
    "OpsPolicySimulationRecord",
    "OpsPolicyTrendSnapshot",
    "list_ops_policy_rules",
    "save_ops_policy_rules",
    "upsert_ops_policy_rule",
    "list_ops_policy_orchestration_runs",
    "run_ops_policy_orchestration",
    "save_ops_policy_schedule",
    "list_ops_policy_schedules",
    "run_due_ops_policy_schedules",
    "simulate_ops_policy_orchestration",
    "list_ops_policy_simulations",
    "release_ops_policy_sync_pause",
    "rollback_ops_policy_execution",
    "list_ops_policy_rollbacks",
    "build_ops_policy_trend_snapshot",
    "list_ops_policy_digest_delivery_templates",
    "query_ops_policy_digest_delivery_templates",
    "copy_ops_policy_digest_delivery_template",
    "set_ops_policy_digest_delivery_template_enabled",
    "delete_ops_policy_digest_delivery_template",
    "save_ops_policy_digest_delivery_template",
    "resolve_ops_policy_digest_delivery_template",
    "generate_ops_policy_hit_digest_report",
    "list_ops_policy_digest_reports",
    "build_ops_policy_digest_template_effects",
    "detect_ops_policy_conflicts",
    "run_ops_policy_inspection_drill",
    "list_ops_policy_inspection_drills",
    "run_field_delivery_wizard",
    "list_field_delivery_wizard_reports",
    "save_ops_policy_digest_schedule",
    "list_ops_policy_digest_schedules",
    "run_due_ops_policy_digest_schedules",
    "build_ops_policy_effect_leaderboard",
    "create_ops_policy_approval_from_preview",
    "list_ops_policy_approvals",
    "approve_ops_policy_approval",
    "reject_ops_policy_approval",
    "preview_ops_policy_actions_for_approval",
    "list_ops_policy_approval_previews",
    "build_ops_policy_impact_analysis",
    "list_ops_policy_impact_analyses",
]
