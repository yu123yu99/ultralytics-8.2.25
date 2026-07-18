"""Facade wrappers for ops governance facade config."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsConfigApprovalSlaReminderRecord,
    OpsConfigChangeApprovalRecord,
    OpsConfigImpactReport,
    OpsQuickFixActionCandidate,
    OpsQuickFixActionPreview,
    OpsQuickFixActionRecord,
    OpsQuickFixIssue,
    OpsQuickFixRunRecord,
)
from yolov8.governance.ops_governance_config import (
    _approve_ops_config_change_approval_impl,
    _execute_ops_config_change_approval_impl,
    _export_ops_config_change_approvals_impl,
    _generate_ops_config_approval_sla_reminders_impl,
    _list_ops_config_approval_sla_reminders_impl,
    _list_ops_config_change_approvals_impl,
    _query_ops_config_change_approvals_impl,
    _reject_ops_config_change_approval_impl,
)
from yolov8.governance.ops_governance_config_impact import (
    _create_ops_config_change_approval_from_impact_impl,
    _estimate_ops_config_change_impact_impl,
    _list_ops_config_impact_reports_impl,
)
from yolov8.governance.ops_governance_quick_fix import (
    _detect_ops_quick_fix_issues_impl,
    _execute_ops_quick_fix_action_impl,
    _list_ops_quick_fix_action_records_impl,
    _list_ops_quick_fix_actions_impl,
    _list_ops_quick_fix_runs_impl,
    _preview_ops_quick_fix_action_impl,
    _run_ops_quick_fix_center_impl,
)
from yolov8.utils.ops_operator import resolve_ops_operator

__all__ = [
    "estimate_ops_config_change_impact",
    "list_ops_config_impact_reports",
    "create_ops_config_change_approval_from_impact",
    "detect_ops_quick_fix_issues",
    "run_ops_quick_fix_center",
    "list_ops_quick_fix_runs",
    "list_ops_quick_fix_actions",
    "list_ops_quick_fix_action_records",
    "preview_ops_quick_fix_action",
    "execute_ops_quick_fix_action",
    "list_ops_config_change_approvals",
    "approve_ops_config_change_approval",
    "execute_ops_config_change_approval",
    "reject_ops_config_change_approval",
    "query_ops_config_change_approvals",
    "export_ops_config_change_approvals",
    "generate_ops_config_approval_sla_reminders",
    "list_ops_config_approval_sla_reminders",
]


def estimate_ops_config_change_impact(
    *,
    project_root: str | Path | None = None,
    change_type: str = "model_default_switch",
    target: str = "",
    model_path: str | Path | None = None,
    camera_id: str = "",
    site_id: str = "",
    rule_id: str = "",
    persist: bool = True,
) -> OpsConfigImpactReport:
    return _estimate_ops_config_change_impact_impl(
        project_root=project_root,
        change_type=change_type,
        target=target,
        model_path=model_path,
        camera_id=camera_id,
        site_id=site_id,
        rule_id=rule_id,
        persist=persist,
    )

def list_ops_config_impact_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsConfigImpactReport]:
    return _list_ops_config_impact_reports_impl(project_root=project_root, limit=limit)

def create_ops_config_change_approval_from_impact(
    impact_report_id: str = "",
    *,
    project_root: str | Path | None = None,
    change_type: str = "model_default_switch",
    target: str = "",
    note: str = "",
) -> OpsConfigChangeApprovalRecord:
    return _create_ops_config_change_approval_from_impact_impl(
        impact_report_id,
        project_root=project_root,
        change_type=change_type,
        target=target,
        note=note,
    )

def detect_ops_quick_fix_issues(
    *,
    project_root: str | Path | None = None,
) -> list[OpsQuickFixIssue]:
    return _detect_ops_quick_fix_issues_impl(project_root=project_root)

def run_ops_quick_fix_center(
    *,
    project_root: str | Path | None = None,
    auto_fix: bool = False,
) -> OpsQuickFixRunRecord:
    return _run_ops_quick_fix_center_impl(project_root=project_root, auto_fix=auto_fix)

def list_ops_quick_fix_runs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsQuickFixRunRecord]:
    return _list_ops_quick_fix_runs_impl(project_root=project_root, limit=limit)

def list_ops_quick_fix_actions(
    *,
    project_root: str | Path | None = None,
) -> list[OpsQuickFixActionCandidate]:
    return _list_ops_quick_fix_actions_impl(project_root=project_root)

def list_ops_quick_fix_action_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsQuickFixActionRecord]:
    return _list_ops_quick_fix_action_records_impl(project_root=project_root, limit=limit)

def preview_ops_quick_fix_action(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    issue_id: str = "",
) -> OpsQuickFixActionPreview:
    return _preview_ops_quick_fix_action_impl(action_key, project_root=project_root, issue_id=issue_id)

def execute_ops_quick_fix_action(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    issue_id: str = "",
    confirmed: bool = False,
    note: str = "",
) -> OpsQuickFixActionRecord:
    return _execute_ops_quick_fix_action_impl(
        action_key,
        project_root=project_root,
        issue_id=issue_id,
        confirmed=confirmed,
        note=note,
    )

def list_ops_config_change_approvals(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
):
    return _list_ops_config_change_approvals_impl(project_root=project_root, limit=limit)

def approve_ops_config_change_approval(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    execute: bool = False,
):
    return _approve_ops_config_change_approval_impl(
        approval_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        note=note,
        execute=execute,
    )

def execute_ops_config_change_approval(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
):
    return _execute_ops_config_change_approval_impl(
        approval_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        note=note,
    )

def reject_ops_config_change_approval(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    reason: str = "",
):
    return _reject_ops_config_change_approval_impl(
        approval_id,
        project_root=project_root,
        operator=resolve_ops_operator(operator),
        reason=reason,
    )

def query_ops_config_change_approvals(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    status: str = "",
    risk_level: str = "",
    change_type: str = "",
    limit: int | None = None,
) -> list[OpsConfigChangeApprovalRecord]:
    return _query_ops_config_change_approvals_impl(
        project_root=project_root,
        query=query,
        status=status,
        risk_level=risk_level,
        change_type=change_type,
        limit=limit,
    )

def export_ops_config_change_approvals(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    status: str = "",
    risk_level: str = "",
    change_type: str = "",
) -> dict[str, Any]:
    return _export_ops_config_change_approvals_impl(
        project_root=project_root,
        query=query,
        status=status,
        risk_level=risk_level,
        change_type=change_type,
    )

def generate_ops_config_approval_sla_reminders(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsConfigApprovalSlaReminderRecord]:
    return _generate_ops_config_approval_sla_reminders_impl(project_root=project_root, now=now)

def list_ops_config_approval_sla_reminders(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsConfigApprovalSlaReminderRecord]:
    return _list_ops_config_approval_sla_reminders_impl(project_root=project_root, limit=limit)
