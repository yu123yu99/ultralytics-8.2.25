"""Facade wrappers for ops governance facade ops."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsCenterColdRestorePreview,
    OpsCenterColdRestoreRecord,
    OpsCenterCompressionRecord,
    OpsGovernanceInspectionRunRecord,
    OpsGovernanceInspectionScheduleRecord,
    OpsGovernanceReportBundle,
    OpsGovernanceSafetyExecutionRecord,
    OpsGovernanceSafetyPreview,
    OpsGovernanceTrendSnapshot,
)
from yolov8.governance.ops_governance_cold_restore import (
    _execute_ops_center_cold_restore_impl,
    _list_ops_center_cold_restore_previews_impl,
    _list_ops_center_cold_restore_records_impl,
    _preview_ops_center_cold_restore_impl,
)
from yolov8.governance.ops_governance_dashboard import (
    _build_ops_governance_dashboard_snapshot_impl,
    _export_ops_governance_report_impl,
    _list_ops_center_compression_records_impl,
    _query_ops_center_cold_archive_impl,
    _run_ops_center_monthly_compression_impl,
)
from yolov8.governance.ops_governance_inspection import (
    _build_ops_governance_trend_snapshot_impl,
    _execute_ops_governance_safety_action_impl,
    _get_ops_governance_inspection_schedule_impl,
    _list_ops_governance_inspection_runs_impl,
    _list_ops_governance_safety_executions_impl,
    _list_ops_governance_safety_previews_impl,
    _list_ops_governance_trend_snapshots_impl,
    _preview_ops_governance_safety_action_impl,
    _repair_ops_ledger_index_health_impl,
    _run_due_ops_governance_inspection_impl,
    _run_ops_governance_inspection_once_impl,
    _save_ops_governance_inspection_schedule_impl,
)

__all__ = [
    "preview_ops_center_cold_restore",
    "list_ops_center_cold_restore_previews",
    "execute_ops_center_cold_restore",
    "list_ops_center_cold_restore_records",
    "build_ops_governance_dashboard_snapshot",
    "export_ops_governance_report",
    "run_ops_center_monthly_compression",
    "list_ops_center_compression_records",
    "query_ops_center_cold_archive",
    "get_ops_governance_inspection_schedule",
    "save_ops_governance_inspection_schedule",
    "list_ops_governance_inspection_runs",
    "run_ops_governance_inspection_once",
    "run_due_ops_governance_inspection",
    "repair_ops_ledger_index_health",
    "build_ops_governance_trend_snapshot",
    "list_ops_governance_trend_snapshots",
    "preview_ops_governance_safety_action",
    "list_ops_governance_safety_previews",
    "execute_ops_governance_safety_action",
    "list_ops_governance_safety_executions",
]


def preview_ops_center_cold_restore(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    month: str = "",
    limit: int = 20,
) -> OpsCenterColdRestorePreview:
    return _preview_ops_center_cold_restore_impl(
        project_root=project_root,
        keyword=keyword,
        month=month,
        limit=limit,
        archive_query=_query_ops_center_cold_archive_impl,
    )

def list_ops_center_cold_restore_previews(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterColdRestorePreview]:
    return _list_ops_center_cold_restore_previews_impl(project_root=project_root, limit=limit)

def execute_ops_center_cold_restore(
    *,
    project_root: str | Path | None = None,
    preview_id: str = "",
    keyword: str = "",
    month: str = "",
    limit: int = 20,
) -> OpsCenterColdRestoreRecord:
    return _execute_ops_center_cold_restore_impl(
        project_root=project_root,
        preview_id=preview_id,
        keyword=keyword,
        month=month,
        limit=limit,
        archive_query=_query_ops_center_cold_archive_impl,
    )

def list_ops_center_cold_restore_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterColdRestoreRecord]:
    return _list_ops_center_cold_restore_records_impl(project_root=project_root, limit=limit)

def build_ops_governance_dashboard_snapshot(
    *,
    project_root: str | Path | None = None,
):
    return _build_ops_governance_dashboard_snapshot_impl(project_root=project_root)

def export_ops_governance_report(
    *,
    project_root: str | Path | None = None,
) -> OpsGovernanceReportBundle:
    return _export_ops_governance_report_impl(project_root=project_root)

def run_ops_center_monthly_compression(
    *,
    project_root: str | Path | None = None,
    retention_days: int = 30,
    rebuild_sqlite: bool = True,
    vacuum: bool = True,
) -> OpsCenterCompressionRecord:
    return _run_ops_center_monthly_compression_impl(
        project_root=project_root,
        retention_days=retention_days,
        rebuild_sqlite=rebuild_sqlite,
        vacuum=vacuum,
    )

def list_ops_center_compression_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
):
    return _list_ops_center_compression_records_impl(project_root=project_root, limit=limit)

def query_ops_center_cold_archive(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    month: str = "",
    limit: int = 80,
) -> list[dict[str, Any]]:
    return _query_ops_center_cold_archive_impl(
        project_root=project_root,
        keyword=keyword,
        month=month,
        limit=limit,
    )

def get_ops_governance_inspection_schedule(
    *,
    project_root: str | Path | None = None,
) -> OpsGovernanceInspectionScheduleRecord:
    return _get_ops_governance_inspection_schedule_impl(project_root=project_root)

def save_ops_governance_inspection_schedule(
    *,
    project_root: str | Path | None = None,
    enabled: bool | None = None,
    interval_hours: int | None = None,
    deliver_to_inbox: bool | None = None,
    site_scope: str | None = None,
    risk_threshold: str | None = None,
    note: str | None = None,
) -> OpsGovernanceInspectionScheduleRecord:
    return _save_ops_governance_inspection_schedule_impl(
        project_root=project_root,
        enabled=enabled,
        interval_hours=interval_hours,
        deliver_to_inbox=deliver_to_inbox,
        site_scope=site_scope,
        risk_threshold=risk_threshold,
        note=note,
    )

def list_ops_governance_inspection_runs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceInspectionRunRecord]:
    return _list_ops_governance_inspection_runs_impl(project_root=project_root, limit=limit)

def run_ops_governance_inspection_once(
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "",
    deliver_to_inbox: bool = True,
    reason: str = "手动巡检",
):
    return _run_ops_governance_inspection_once_impl(
        project_root=project_root,
        schedule_id=schedule_id,
        deliver_to_inbox=deliver_to_inbox,
        reason=reason,
    )

def run_due_ops_governance_inspection(
    *,
    project_root: str | Path | None = None,
    reason: str = "治理中心定时巡检",
):
    return _run_due_ops_governance_inspection_impl(project_root=project_root, reason=reason)

def repair_ops_ledger_index_health(
    *,
    project_root: str | Path | None = None,
    note: str = "",
):
    return _repair_ops_ledger_index_health_impl(project_root=project_root, note=note)

def build_ops_governance_trend_snapshot(
    *,
    project_root: str | Path | None = None,
    days: int = 7,
) -> OpsGovernanceTrendSnapshot:
    return _build_ops_governance_trend_snapshot_impl(project_root=project_root, days=days)

def list_ops_governance_trend_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceTrendSnapshot]:
    return _list_ops_governance_trend_snapshots_impl(project_root=project_root, limit=limit)

def preview_ops_governance_safety_action(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    target: str = "",
    payload: dict[str, Any] | None = None,
) -> OpsGovernanceSafetyPreview:
    return _preview_ops_governance_safety_action_impl(
        action_key,
        project_root=project_root,
        target=target,
        payload=payload,
    )

def list_ops_governance_safety_previews(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSafetyPreview]:
    return _list_ops_governance_safety_previews_impl(project_root=project_root, limit=limit)

def execute_ops_governance_safety_action(
    action_key: str = "",
    *,
    project_root: str | Path | None = None,
    preview_id: str = "",
    confirmed: bool = False,
    target: str = "",
    note: str = "",
):
    return _execute_ops_governance_safety_action_impl(
        action_key,
        project_root=project_root,
        preview_id=preview_id,
        confirmed=confirmed,
        target=target,
        note=note,
    )

def list_ops_governance_safety_executions(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSafetyExecutionRecord]:
    return _list_ops_governance_safety_executions_impl(project_root=project_root, limit=limit)
