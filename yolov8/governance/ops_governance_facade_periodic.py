"""Facade wrappers for ops governance facade periodic."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsPeriodicDigestScheduleRecord,
)
from yolov8.utils.ops_feature_hub_records_runtime import (
    OpsPeriodicDigestReport,
)
from yolov8.governance.ops_governance_periodic import (
    _archive_ops_periodic_digest_report_impl,
    _export_ops_periodic_digest_bundle_impl,
    _generate_ops_periodic_digest_report_impl,
    _list_ops_periodic_digest_reports_impl,
    _list_ops_periodic_digest_schedules_impl,
    _record_ops_periodic_digest_distribution_impl,
    _run_due_ops_periodic_digest_schedules_impl,
    _save_ops_periodic_digest_schedule_impl,
    _update_ops_periodic_digest_report_impl,
)

__all__ = [
    "generate_ops_periodic_digest_report",
    "list_ops_periodic_digest_reports",
    "update_ops_periodic_digest_report",
    "archive_ops_periodic_digest_report",
    "record_ops_periodic_digest_distribution",
    "save_ops_periodic_digest_schedule",
    "list_ops_periodic_digest_schedules",
    "run_due_ops_periodic_digest_schedules",
    "export_ops_periodic_digest_bundle",
]


def generate_ops_periodic_digest_report(
    *,
    period_type: str = "weekly",
    project_root: str | Path | None = None,
    anchor_time: datetime | None = None,
    site_filter: str = "",
    schedule_id: str = "",
) -> OpsPeriodicDigestReport:
    return _generate_ops_periodic_digest_report_impl(
        period_type=period_type,
        project_root=project_root,
        anchor_time=anchor_time,
        site_filter=site_filter,
        schedule_id=schedule_id,
    )

def list_ops_periodic_digest_reports(
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    site_filter: str | None = None,
    include_archived: bool = True,
    limit: int | None = None,
) -> list[OpsPeriodicDigestReport]:
    return _list_ops_periodic_digest_reports_impl(
        project_root=project_root,
        period_type=period_type,
        site_filter=site_filter,
        include_archived=include_archived,
        limit=limit,
    )

def update_ops_periodic_digest_report(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    signoff_status: str | None = None,
    signed_by: str | None = None,
    archive_dir: str | None = None,
    archived: bool | None = None,
) -> OpsPeriodicDigestReport:
    return _update_ops_periodic_digest_report_impl(
        report_id,
        project_root=project_root,
        signoff_status=signoff_status,
        signed_by=signed_by,
        archive_dir=archive_dir,
        archived=archived,
    )

def archive_ops_periodic_digest_report(
    report_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsPeriodicDigestReport:
    return _archive_ops_periodic_digest_report_impl(report_id, project_root=project_root)

def record_ops_periodic_digest_distribution(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    channel: str = "邮件",
    recipient: str = "现场团队",
    note: str = "",
) -> OpsPeriodicDigestReport:
    return _record_ops_periodic_digest_distribution_impl(
        report_id,
        project_root=project_root,
        channel=channel,
        recipient=recipient,
        note=note,
    )

def save_ops_periodic_digest_schedule(
    *,
    period_type: str = "weekly",
    project_root: str | Path | None = None,
    site_filter: str = "",
    hour: int = 9,
    minute: int = 0,
    enabled: bool = True,
    auto_archive: bool = True,
    distribution_targets: list[str] | None = None,
    note: str = "",
) -> OpsPeriodicDigestScheduleRecord:
    return _save_ops_periodic_digest_schedule_impl(
        period_type=period_type,
        project_root=project_root,
        site_filter=site_filter,
        hour=hour,
        minute=minute,
        enabled=enabled,
        auto_archive=auto_archive,
        distribution_targets=distribution_targets,
        note=note,
    )

def list_ops_periodic_digest_schedules(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPeriodicDigestScheduleRecord]:
    return _list_ops_periodic_digest_schedules_impl(project_root=project_root)

def run_due_ops_periodic_digest_schedules(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPeriodicDigestReport]:
    return _run_due_ops_periodic_digest_schedules_impl(project_root=project_root, now=now)

def export_ops_periodic_digest_bundle(
    report_ids: list[str] | None = None,
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    site_filter: str | None = None,
) -> dict[str, Any]:
    return _export_ops_periodic_digest_bundle_impl(
        report_ids,
        project_root=project_root,
        period_type=period_type,
        site_filter=site_filter,
    )
