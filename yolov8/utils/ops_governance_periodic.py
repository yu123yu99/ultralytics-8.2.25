"""Ops governance periodic digest report implementations."""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsPeriodicDigestReport,
    OpsPeriodicDigestScheduleRecord,
)


class _HubProxy:
    def __getattr__(self, name: str) -> Any:
        return getattr(import_module("yolov8.utils.ops_feature_hub"), name)


_hub = _HubProxy()


def _next_ops_periodic_digest_run_impl(hour: int, minute: int, now: datetime | None = None) -> datetime:
    current = now or datetime.now()
    target = current.replace(
        hour=max(0, min(int(hour), 23)),
        minute=max(0, min(int(minute), 59)),
        second=0,
        microsecond=0,
    )
    if target <= current:
        target += timedelta(days=1)
    return target


def _generate_ops_periodic_digest_report_impl(
    *,
    period_type: str = "weekly",
    project_root: str | Path | None = None,
    anchor_time: datetime | None = None,
    site_filter: str = "",
    schedule_id: str = "",
) -> OpsPeriodicDigestReport:
    root = _hub._get_project_root(project_root)
    now = anchor_time or datetime.now()
    normalized_period = "monthly" if str(period_type).lower() in {"monthly", "month", "月报"} else "weekly"
    window_days = 30 if normalized_period == "monthly" else 7
    site_scope_label = _hub._periodic_site_scope_label(site_filter)
    start_at = datetime(now.year, now.month, now.day) - timedelta(days=window_days - 1)
    end_at = now
    period_label = f"{start_at.strftime('%Y-%m-%d')} 至 {end_at.strftime('%Y-%m-%d')}"
    report_id = f"ops_digest_{normalized_period}_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "periodic_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    guard_events = [
        item
        for item in _hub.list_runtime_guard_alert_events(project_root=root, limit=500)
        if _hub._time_in_window(item.created_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    health_followups = [
        item
        for item in _hub.list_multi_site_health_prediction_followups(project_root=root, limit=500)
        if _hub._time_in_window(item.created_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    observations = [
        item
        for item in _hub.list_model_release_observations(project_root=root)[:500]
        if _hub._time_in_window(item.generated_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    batch_tasks = [
        item
        for item in _hub.list_multi_site_batch_tasks(project_root=root, limit=500)
        if _hub._time_in_window(item.created_at, start_at, end_at)
        and (
            not site_filter
            or site_filter in str(item.site_group or "")
            or any(site_filter in f"{getattr(site, 'site_id', '')}{getattr(site, 'site_name', '')}" for site in (item.items or []))
        )
    ]
    validation_reports = [
        item
        for item in _hub.list_validation_report_records(project_root=root, limit=500)
        if _hub._time_in_window(item.generated_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    acceptance_reports = [
        item
        for item in _hub.list_field_acceptance_score_reports(project_root=root, limit=500)
        if _hub._time_in_window(item.generated_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    policy_runs = [
        item
        for item in _hub.list_ops_policy_orchestration_runs(project_root=root, limit=500)
        if _hub._time_in_window(item.executed_at, start_at, end_at) and _hub._periodic_report_match_site(item, site_filter)
    ]
    duty_reports = [
        item
        for item in _hub.list_production_duty_daily_reports(project_root=root, limit=500)
        if _hub._time_in_window(item.generated_at, start_at, end_at)
    ]
    batch_failures = sum(int(item.failed_count or 0) for item in batch_tasks)
    overview = _hub.build_multi_site_ops_overview(project_root=root, persist=False)
    if site_filter:
        overview = [item for item in overview if _hub._periodic_report_match_site(item, site_filter)]
    high_risk_sites = [item for item in overview if _hub._to_float(getattr(item, "risk_score", 0.0)) >= 70.0]
    top_site = high_risk_sites[0] if high_risk_sites else (overview[0] if overview else None)

    summary_items = [
        f"站点范围 {site_scope_label}",
        f"运行守护联动 {len(guard_events)} 次",
        f"健康预测自动联动 {len(health_followups)} 次",
        f"上线观察 {len(observations)} 次",
        f"批量任务失败站点 {batch_failures} 个",
        f"模型验证报告 {len(validation_reports)} 份",
        f"验收评分报告 {len(acceptance_reports)} 份",
        f"策略编排执行 {len(policy_runs)} 次",
        f"值班日报 {len(duty_reports)} 份",
    ]
    if top_site is not None:
        summary_items.append(
            f"当前最高风险站点：{top_site.site_name}（{top_site.risk_level}风险 {top_site.risk_score:.1f}）"
        )

    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    pdf_path = report_dir / f"{report_id}.pdf"
    json_path = report_dir / f"{report_id}.json"
    title = "运维月报中心台账" if normalized_period == "monthly" else "运维周报中心台账"
    lines = [
        f"# {title}",
        "",
        f"- 生成时间：{_hub._now_text(now)}",
        f"- 周期：{period_label}",
        "",
        "## 核心摘要",
        *[f"- {item}" for item in summary_items],
        "",
        "## 风险关注",
        f"- 高风险站点：{len(high_risk_sites)} 个",
        f"- 上线观察待回滚建议：{sum(1 for item in observations if '回滚' in str(item.verdict or ''))} 条",
        f"- 批量任务失败批次：{sum(1 for item in batch_tasks if int(item.failed_count or 0) > 0)} 条",
        f"- 策略编排高风险：{sum(1 for item in policy_runs if item.severity == '高')} 条",
        "",
        "## 最近交付材料",
    ]
    for record in validation_reports[:3]:
        lines.append(f"- 模型验证：{record.generated_at} | {Path(record.model_path).name or record.model_path}")
    for record in acceptance_reports[:3]:
        lines.append(f"- 验收评分：{record.generated_at} | 分数 {record.score:.1f} | {record.grade}")
    if policy_runs:
        lines.extend(["", "## 策略编排留痕"])
        for record in policy_runs[:5]:
            lines.append(f"- {record.executed_at} | {record.rule_name} | {record.site_name or '全局'} | {record.summary}")
    if len(lines) <= 14:
        lines.append("- 本周期内暂无新的交付材料。")
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, title), encoding="utf-8")
    _hub._write_pdf_report(pdf_path, title, [line for line in markdown_text.splitlines() if line.strip()])

    record = OpsPeriodicDigestReport(
        report_id=report_id,
        generated_at=_hub._now_text(now),
        period_type=normalized_period,
        period_label=period_label,
        start_at=start_at.strftime("%Y-%m-%d %H:%M:%S"),
        end_at=end_at.strftime("%Y-%m-%d %H:%M:%S"),
        runtime_guard_total=len(guard_events),
        health_prediction_total=len(health_followups),
        observation_total=len(observations),
        batch_failure_total=batch_failures,
        validation_total=len(validation_reports),
        acceptance_total=len(acceptance_reports),
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        site_filter=site_filter,
        site_scope_label=site_scope_label,
        schedule_id=schedule_id,
        summary_items=summary_items,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_periodic_report_path(root), "reports")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_periodic_report_path(root), "reports", rows[:120])
    return record


def _list_ops_periodic_digest_reports_impl(
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    site_filter: str | None = None,
    include_archived: bool = True,
    limit: int | None = None,
) -> list[OpsPeriodicDigestReport]:
    records = _hub._list_records_from_index(
        _hub._ops_periodic_report_path(project_root),
        "reports",
        OpsPeriodicDigestReport,
    )
    if period_type and period_type not in {"全部", "all"}:
        normalized = "monthly" if str(period_type).lower() in {"monthly", "month", "月报"} else "weekly"
        records = [item for item in records if item.period_type == normalized]
    if site_filter:
        records = [
            item
            for item in records
            if site_filter in str(item.site_scope_label or "") or site_filter in str(item.site_filter or "")
        ]
    if not include_archived:
        records = [item for item in records if not bool(item.archived)]
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _update_ops_periodic_digest_report_impl(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    signoff_status: str | None = None,
    signed_by: str | None = None,
    archive_dir: str | None = None,
    archived: bool | None = None,
) -> OpsPeriodicDigestReport:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_periodic_report_path(root), "reports")
    now_text = _hub._now_text()
    for row in rows:
        if not isinstance(row, dict) or str(row.get("report_id", "") or "") != str(report_id):
            continue
        if signoff_status is not None:
            row["signoff_status"] = str(signoff_status)
            if signoff_status not in {"待签收", "待签字"}:
                row["signed_at"] = now_text
        if signed_by is not None:
            row["signed_by"] = str(signed_by or "")
        if archived is not None:
            row["archived"] = bool(archived)
            row["archived_at"] = now_text if archived else ""
        if archive_dir is not None:
            row["archive_dir"] = str(archive_dir or "")
        _hub._write_list_payload(_hub._ops_periodic_report_path(root), "reports", rows)
        json_path = Path(str(row.get("json_path", "") or ""))
        if json_path.is_file():
            _hub._write_json(json_path, row)
        return OpsPeriodicDigestReport(**row)
    raise KeyError(f"未找到周期报告：{report_id}")


def _archive_ops_periodic_digest_report_impl(
    report_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsPeriodicDigestReport:
    root = _hub._get_project_root(project_root)
    report = next((item for item in _list_ops_periodic_digest_reports_impl(project_root=root) if item.report_id == report_id), None)
    if report is None:
        raise KeyError(f"未找到周期报告：{report_id}")
    archive_dir = _hub._ops_center_dir(root) / "periodic_reports" / "archive" / report_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path_text in (report.markdown_path, report.html_path, report.pdf_path, report.json_path):
        path = Path(str(path_text or ""))
        if path.is_file():
            shutil.copy2(path, archive_dir / path.name)
    return _update_ops_periodic_digest_report_impl(
        report_id,
        project_root=root,
        archived=True,
        archive_dir=str(archive_dir),
    )


def _record_ops_periodic_digest_distribution_impl(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    channel: str = "邮件",
    recipient: str = "现场团队",
    note: str = "",
) -> OpsPeriodicDigestReport:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_periodic_report_path(root), "reports")
    for row in rows:
        if not isinstance(row, dict) or str(row.get("report_id", "") or "") != str(report_id):
            continue
        records = list(row.get("distribution_records") or [])
        records.insert(
            0,
            {
                "distributed_at": _hub._now_text(),
                "channel": channel,
                "recipient": recipient,
                "note": note,
            },
        )
        row["distribution_records"] = records[:20]
        _hub._write_list_payload(_hub._ops_periodic_report_path(root), "reports", rows)
        json_path = Path(str(row.get("json_path", "") or ""))
        if json_path.is_file():
            _hub._write_json(json_path, row)
        return OpsPeriodicDigestReport(**row)
    raise KeyError(f"未找到周期报告：{report_id}")


def _save_ops_periodic_digest_schedule_impl(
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
    root = _hub._get_project_root(project_root)
    normalized_period = "monthly" if str(period_type).lower() in {"monthly", "month", "月报"} else "weekly"
    rows = _hub._read_list_payload(_hub._ops_periodic_schedule_path(root), "schedules")
    schedule_id = f"ops_digest_schedule_{normalized_period}_{_hub._slug(site_filter or 'all', 'all')}"
    now_text = _hub._now_text()
    next_run = _next_ops_periodic_digest_run_impl(hour, minute)
    payload = {
        "schedule_id": schedule_id,
        "created_at": now_text,
        "updated_at": now_text,
        "period_type": normalized_period,
        "site_filter": site_filter,
        "site_scope_label": _hub._periodic_site_scope_label(site_filter),
        "hour": max(0, min(int(hour), 23)),
        "minute": max(0, min(int(minute), 59)),
        "enabled": bool(enabled),
        "auto_archive": bool(auto_archive),
        "last_run_at": "",
        "next_run_at": next_run.strftime("%Y-%m-%d %H:%M:%S"),
        "last_report_id": "",
        "distribution_targets": list(distribution_targets or []),
        "note": note,
    }
    remaining = [row for row in rows if not (isinstance(row, dict) and str(row.get("schedule_id", "")) == schedule_id)]
    remaining.insert(0, payload)
    _hub._write_list_payload(_hub._ops_periodic_schedule_path(root), "schedules", remaining[:40])
    return OpsPeriodicDigestScheduleRecord(**payload)


def _list_ops_periodic_digest_schedules_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPeriodicDigestScheduleRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_periodic_schedule_path(project_root),
        "schedules",
        OpsPeriodicDigestScheduleRecord,
    )
    return sorted(records, key=lambda item: item.updated_at, reverse=True)


def _run_due_ops_periodic_digest_schedules_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPeriodicDigestReport]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    rows = _hub._read_list_payload(_hub._ops_periodic_schedule_path(root), "schedules")
    generated: list[OpsPeriodicDigestReport] = []
    for row in rows:
        if not isinstance(row, dict) or not bool(row.get("enabled", True)):
            continue
        next_run = _hub._parse_time(str(row.get("next_run_at", "") or ""))
        if next_run is not None and next_run > current:
            continue
        report = _generate_ops_periodic_digest_report_impl(
            period_type=str(row.get("period_type", "weekly") or "weekly"),
            project_root=root,
            anchor_time=current,
            site_filter=str(row.get("site_filter", "") or ""),
            schedule_id=str(row.get("schedule_id", "") or ""),
        )
        if bool(row.get("auto_archive", True)):
            report = _archive_ops_periodic_digest_report_impl(report.report_id, project_root=root)
        for recipient in list(row.get("distribution_targets") or []):
            report = _record_ops_periodic_digest_distribution_impl(
                report.report_id,
                project_root=root,
                channel="自动分发",
                recipient=str(recipient),
                note="排程自动分发",
            )
        row["updated_at"] = _hub._now_text(current)
        row["last_run_at"] = _hub._now_text(current)
        row["last_report_id"] = report.report_id
        row["next_run_at"] = _next_ops_periodic_digest_run_impl(
            int(row.get("hour", 9) or 9),
            int(row.get("minute", 0) or 0),
            current,
        ).strftime("%Y-%m-%d %H:%M:%S")
        generated.append(report)
    _hub._write_list_payload(_hub._ops_periodic_schedule_path(root), "schedules", rows[:40])
    return generated


def _export_ops_periodic_digest_bundle_impl(
    report_ids: list[str] | None = None,
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    site_filter: str | None = None,
) -> dict[str, Any]:
    root = _hub._get_project_root(project_root)
    reports = _list_ops_periodic_digest_reports_impl(
        project_root=root,
        period_type=period_type,
        site_filter=site_filter,
        include_archived=True,
    )
    if report_ids:
        targets = {str(item) for item in report_ids if str(item)}
        reports = [item for item in reports if item.report_id in targets]
    bundle_id = f"ops_periodic_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    bundle_dir = _hub._ops_center_dir(root) / "periodic_reports" / "exports" / bundle_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "manifest.json"
    copied_files: list[str] = []
    for report in reports:
        target_dir = bundle_dir / report.report_id
        target_dir.mkdir(parents=True, exist_ok=True)
        for path_text in (report.markdown_path, report.html_path, report.pdf_path, report.json_path):
            path = Path(str(path_text or ""))
            if path.is_file():
                shutil.copy2(path, target_dir / path.name)
                copied_files.append(str(target_dir / path.name))
    zip_path = bundle_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in bundle_dir.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(bundle_dir))
    payload = {
        "bundle_id": bundle_id,
        "bundle_dir": str(bundle_dir),
        "manifest_path": str(manifest_path),
        "zip_path": str(zip_path),
        "report_count": len(reports),
        "site_filter": site_filter or "",
        "period_type": period_type or "",
        "files": copied_files,
    }
    _hub._write_json(manifest_path, payload)
    return payload
