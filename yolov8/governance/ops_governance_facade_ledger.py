"""Facade wrappers for ops governance facade ledger."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsGlobalSearchResult,
    OpsGovernanceSearchExport,
    OpsLedgerAutoSyncState,
    OpsLedgerIndexHealthAdvice,
    OpsLedgerModuleBackupRecord,
    OpsLedgerSQLiteSnapshot,
    OpsLedgerSlowQueryRecord,
    OpsLedgerSyncMetric,
    OpsSearchTemplateRecord,
)
from yolov8.governance.ops_governance_ledger import (
    _analyze_ops_ledger_index_health_impl,
    _apply_ops_search_template_impl,
    _backup_ops_ledger_module_impl,
    _delete_ops_search_template_impl,
    _export_ops_center_search_results_impl,
    _get_ops_ledger_auto_sync_state_impl,
    _list_ops_center_sqlite_ledger_snapshots_impl,
    _list_ops_governance_search_exports_impl,
    _list_ops_ledger_index_health_advices_impl,
    _list_ops_ledger_module_backups_impl,
    _list_ops_ledger_slow_queries_impl,
    _list_ops_ledger_sync_metrics_impl,
    _list_ops_search_templates_impl,
    _restore_ops_ledger_module_backup_impl,
    _run_due_ops_ledger_auto_sync_impl,
    _run_ops_ledger_incremental_sync_impl,
    _save_ops_search_template_impl,
    _search_ops_center_ledger_impl,
    _set_ops_ledger_auto_sync_state_impl,
    _sync_ops_center_sqlite_ledger_impl,
    _verify_ops_ledger_integrity_impl,
)

__all__ = [
    "sync_ops_center_sqlite_ledger",
    "list_ops_ledger_sync_metrics",
    "list_ops_ledger_slow_queries",
    "list_ops_center_sqlite_ledger_snapshots",
    "get_ops_ledger_auto_sync_state",
    "set_ops_ledger_auto_sync_state",
    "run_ops_ledger_incremental_sync",
    "run_due_ops_ledger_auto_sync",
    "analyze_ops_ledger_index_health",
    "list_ops_ledger_index_health_advices",
    "search_ops_center_ledger",
    "export_ops_center_search_results",
    "apply_ops_search_template",
    "delete_ops_search_template",
    "list_ops_governance_search_exports",
    "save_ops_search_template",
    "list_ops_search_templates",
    "backup_ops_ledger_module",
    "restore_ops_ledger_module_backup",
    "list_ops_ledger_module_backups",
    "verify_ops_ledger_integrity",
]


def sync_ops_center_sqlite_ledger(
    *,
    project_root: str | Path | None = None,
    rebuild: bool = True,
):
    return _sync_ops_center_sqlite_ledger_impl(project_root=project_root, rebuild=rebuild)

def list_ops_ledger_sync_metrics(
    *,
    project_root: str | Path | None = None,
    status: str = "",
    limit: int | None = None,
) -> list[OpsLedgerSyncMetric]:
    return _list_ops_ledger_sync_metrics_impl(project_root=project_root, status=status, limit=limit)

def list_ops_ledger_slow_queries(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerSlowQueryRecord]:
    return _list_ops_ledger_slow_queries_impl(project_root=project_root, limit=limit)

def list_ops_center_sqlite_ledger_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerSQLiteSnapshot]:
    return _list_ops_center_sqlite_ledger_snapshots_impl(project_root=project_root, limit=limit)

def get_ops_ledger_auto_sync_state(
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerAutoSyncState:
    return _get_ops_ledger_auto_sync_state_impl(project_root=project_root)

def set_ops_ledger_auto_sync_state(
    *,
    project_root: str | Path | None = None,
    enabled: bool | None = None,
    interval_minutes: int | None = None,
    pending_reason: str | None = None,
    last_status: str | None = None,
    last_error: str | None = None,
) -> OpsLedgerAutoSyncState:
    return _set_ops_ledger_auto_sync_state_impl(
        project_root=project_root,
        enabled=enabled,
        interval_minutes=interval_minutes,
        pending_reason=pending_reason,
        last_status=last_status,
        last_error=last_error,
    )

def run_ops_ledger_incremental_sync(
    *,
    project_root: str | Path | None = None,
    reason: str = "手动触发",
    force: bool = False,
) -> OpsLedgerSQLiteSnapshot:
    return _run_ops_ledger_incremental_sync_impl(project_root=project_root, reason=reason, force=force)

def run_due_ops_ledger_auto_sync(
    *,
    project_root: str | Path | None = None,
    reason: str = "定时任务",
) -> OpsLedgerAutoSyncState:
    return _run_due_ops_ledger_auto_sync_impl(project_root=project_root, reason=reason)

def analyze_ops_ledger_index_health(
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerIndexHealthAdvice:
    return _analyze_ops_ledger_index_health_impl(project_root=project_root)

def list_ops_ledger_index_health_advices(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerIndexHealthAdvice]:
    return _list_ops_ledger_index_health_advices_impl(project_root=project_root, limit=limit)

def search_ops_center_ledger(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    modules: list[str] | tuple[str, ...] | None = None,
    status: str = "",
    site: str = "",
    camera: str = "",
    risk_level: str = "",
    start_at: str = "",
    end_at: str = "",
    limit: int = 80,
    offset: int = 0,
    rebuild_if_missing: bool = True,
    slow_query_threshold_ms: float = 300.0,
) -> list[OpsGlobalSearchResult]:
    return _search_ops_center_ledger_impl(
        query,
        project_root=project_root,
        modules=modules,
        status=status,
        site=site,
        camera=camera,
        risk_level=risk_level,
        start_at=start_at,
        end_at=end_at,
        limit=limit,
        offset=offset,
        rebuild_if_missing=rebuild_if_missing,
        slow_query_threshold_ms=slow_query_threshold_ms,
    )

def export_ops_center_search_results(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    modules: list[str] | tuple[str, ...] | None = None,
    status: str = "",
    site: str = "",
    camera: str = "",
    risk_level: str = "",
    start_at: str = "",
    end_at: str = "",
    results: list[OpsGlobalSearchResult] | None = None,
) -> OpsGovernanceSearchExport:
    return _export_ops_center_search_results_impl(
        query,
        project_root=project_root,
        modules=modules,
        status=status,
        site=site,
        camera=camera,
        risk_level=risk_level,
        start_at=start_at,
        end_at=end_at,
        results=results,
    )

def apply_ops_search_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    limit: int = 80,
) -> tuple[OpsSearchTemplateRecord, list[OpsGlobalSearchResult]]:
    return _apply_ops_search_template_impl(template_id, project_root=project_root, limit=limit)

def delete_ops_search_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    return _delete_ops_search_template_impl(template_id, project_root=project_root)

def list_ops_governance_search_exports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSearchExport]:
    return _list_ops_governance_search_exports_impl(project_root=project_root, limit=limit)

def save_ops_search_template(
    name: str,
    *,
    project_root: str | Path | None = None,
    query: str = "",
    filters: dict | None = None,
    template_id: str = "",
    enabled: bool = True,
    note: str = "",
    group_name: str = "默认分组",
    site_group: str = "全部站点",
    risk_level: str = "全部风险",
    scenario: str = "通用场景",
    shared: bool = False,
    tags: list[str] | None = None,
) -> OpsSearchTemplateRecord:
    return _save_ops_search_template_impl(
        name,
        project_root=project_root,
        query=query,
        filters=filters,
        template_id=template_id,
        enabled=enabled,
        note=note,
        group_name=group_name,
        site_group=site_group,
        risk_level=risk_level,
        scenario=scenario,
        shared=shared,
        tags=tags,
    )

def list_ops_search_templates(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
    group_name: str = "",
    site_group: str = "",
    risk_level: str = "",
    scenario: str = "",
    shared_only: bool = False,
    limit: int | None = None,
) -> list[OpsSearchTemplateRecord]:
    return _list_ops_search_templates_impl(
        project_root=project_root,
        enabled_only=enabled_only,
        group_name=group_name,
        site_group=site_group,
        risk_level=risk_level,
        scenario=scenario,
        shared_only=shared_only,
        limit=limit,
    )

def backup_ops_ledger_module(
    module: str,
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerModuleBackupRecord:
    return _backup_ops_ledger_module_impl(module, project_root=project_root)

def restore_ops_ledger_module_backup(
    backup_zip_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerModuleBackupRecord:
    return _restore_ops_ledger_module_backup_impl(backup_zip_path, project_root=project_root)

def list_ops_ledger_module_backups(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerModuleBackupRecord]:
    return _list_ops_ledger_module_backups_impl(project_root=project_root, limit=limit)

def verify_ops_ledger_integrity() -> bool:
    return _verify_ops_ledger_integrity_impl()
