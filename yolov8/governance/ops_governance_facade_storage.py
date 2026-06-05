"""Facade wrappers for ops governance facade storage."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsCenterStoragePolicy,
    OpsCenterStorageRestoreRecord,
    OpsLedgerIndexRepairRecord,
    OpsLedgerSlowQueryRecord,
)
from yolov8.utils.ops_feature_hub_records_runtime import (
    OpsCenterStorageTieringRecord,
    OpsCorrelationReport,
    OpsTimelineEvent,
)
from yolov8.governance.ops_governance_closed_loop import (
    _build_model_data_runtime_correlation_report_impl,
    _build_ops_closed_loop_timeline_impl,
    _list_ops_correlation_reports_impl,
)
from yolov8.governance.ops_governance_storage import (
    _get_ops_center_storage_policy_impl,
    _list_ops_center_storage_restore_records_impl,
    _list_ops_center_storage_tiering_records_impl,
    _list_ops_ledger_index_repairs_impl,
    _record_ops_ledger_slow_query_impl,
    _restore_ops_center_archive_bundle_impl,
    _run_ops_center_history_cleanup_impl,
    _run_ops_center_storage_tiering_impl,
    _set_ops_center_storage_policy_impl,
)

__all__ = [
    "list_ops_correlation_reports",
    "build_model_data_runtime_correlation_report",
    "build_ops_closed_loop_timeline",
    "get_ops_center_storage_policy",
    "set_ops_center_storage_policy",
    "run_ops_center_storage_tiering",
    "list_ops_center_storage_tiering_records",
    "run_ops_center_history_cleanup",
    "restore_ops_center_archive_bundle",
    "list_ops_center_storage_restore_records",
    "record_ops_ledger_slow_query",
    "list_ops_ledger_index_repairs",
]


def list_ops_correlation_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCorrelationReport]:
    return _list_ops_correlation_reports_impl(project_root=project_root, limit=limit)

def build_model_data_runtime_correlation_report(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    output_dir: str | Path | None = None,
) -> OpsCorrelationReport:
    return _build_model_data_runtime_correlation_report_impl(
        project_root=project_root,
        release_id=release_id,
        output_dir=output_dir,
    )

def build_ops_closed_loop_timeline(
    *,
    project_root: str | Path | None = None,
    event_type: str | None = None,
    start_at: str | datetime | None = None,
    end_at: str | datetime | None = None,
    limit: int | None = 200,
) -> list[OpsTimelineEvent]:
    return _build_ops_closed_loop_timeline_impl(
        project_root=project_root,
        event_type=event_type,
        start_at=start_at,
        end_at=end_at,
        limit=limit,
    )

def get_ops_center_storage_policy(
    *,
    project_root: str | Path | None = None,
) -> OpsCenterStoragePolicy:
    return _get_ops_center_storage_policy_impl(project_root=project_root)

def set_ops_center_storage_policy(
    *,
    project_root: str | Path | None = None,
    retention_days: int | None = None,
    archive_retention_days: int | None = None,
    hot_index_limit: int | None = None,
    cleanup_enabled: bool | None = None,
    compress: bool | None = None,
    note: str = "",
) -> OpsCenterStoragePolicy:
    return _set_ops_center_storage_policy_impl(
        project_root=project_root,
        retention_days=retention_days,
        archive_retention_days=archive_retention_days,
        hot_index_limit=hot_index_limit,
        cleanup_enabled=cleanup_enabled,
        compress=compress,
        note=note,
    )

def run_ops_center_storage_tiering(
    *,
    project_root: str | Path | None = None,
    retention_days: int | None = None,
    compress: bool | None = None,
) -> OpsCenterStorageTieringRecord:
    return _run_ops_center_storage_tiering_impl(
        project_root=project_root,
        retention_days=retention_days,
        compress=compress,
    )

def list_ops_center_storage_tiering_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterStorageTieringRecord]:
    return _list_ops_center_storage_tiering_records_impl(project_root=project_root, limit=limit)

def run_ops_center_history_cleanup(
    *,
    project_root: str | Path | None = None,
    archive_retention_days: int | None = None,
    keep_latest: int = 2,
) -> dict[str, Any]:
    return _run_ops_center_history_cleanup_impl(
        project_root=project_root,
        archive_retention_days=archive_retention_days,
        keep_latest=keep_latest,
    )

def restore_ops_center_archive_bundle(
    tiering_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsCenterStorageRestoreRecord:
    return _restore_ops_center_archive_bundle_impl(
        tiering_id,
        project_root=project_root,
    )

def list_ops_center_storage_restore_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterStorageRestoreRecord]:
    return _list_ops_center_storage_restore_records_impl(project_root=project_root, limit=limit)

def record_ops_ledger_slow_query(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    filters: dict[str, Any] | None = None,
    duration_ms: float = 0.0,
    result_count: int = 0,
    threshold_ms: float = 0.0,
) -> OpsLedgerSlowQueryRecord:
    return _record_ops_ledger_slow_query_impl(
        project_root=project_root,
        query=query,
        filters=filters,
        duration_ms=duration_ms,
        result_count=result_count,
        threshold_ms=threshold_ms,
    )

def list_ops_ledger_index_repairs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerIndexRepairRecord]:
    return _list_ops_ledger_index_repairs_impl(project_root=project_root, limit=limit)
