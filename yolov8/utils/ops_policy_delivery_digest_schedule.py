"""Digest schedule persistence and execution for ops policy delivery."""

from __future__ import annotations

from yolov8.utils.ops_policy_delivery_common import (
    OpsPolicyDigestReport,
    OpsPolicyDigestScheduleRecord,
    Path,
    _generate_ops_policy_hit_digest_report_impl,
    _hub,
    _list_policy_records,
    _next_ops_policy_digest_schedule_run,
    _read_policy_rows,
    _resolve_ops_policy_digest_delivery_template_impl,
    _sync_ops_policy_inbox,
    _write_policy_rows,
    datetime,
)


def _save_ops_policy_digest_schedule_impl(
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
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    now_text = _hub._now_text(current)
    normalized_period = "daily" if str(period_type).lower() in {"daily", "day", "日报"} else "weekly"
    normalized_id = _hub._slug(schedule_id or f"ops_policy_digest_{normalized_period}", f"ops_policy_digest_{normalized_period}")
    rows = _read_policy_rows(root, "digest_schedules")
    existing = next((row for row in rows if isinstance(row, dict) and str(row.get("schedule_id", "")) == normalized_id), {})
    template_id = str(
        delivery_template_id if delivery_template_id is not None else existing.get("delivery_template_id", "")
    ).strip()
    template_name = str(existing.get("delivery_template_name") or "")
    template = _resolve_ops_policy_digest_delivery_template_impl(template_id, project_root=root) if template_id else None
    if template is not None:
        template_name = template.name
        delivery_site_group = template.site_group
        delivery_site_ids = template.delivery_site_ids
        delivery_message_types = template.delivery_message_types
    normalized_group = str(
        delivery_site_group if delivery_site_group is not None else existing.get("delivery_site_group", "")
    ).strip()
    resolved_site_ids, resolved_site_names = _hub._resolve_ops_policy_digest_delivery_sites(
        root,
        delivery_site_ids if delivery_site_ids is not None else list(existing.get("delivery_site_ids") or []),
        delivery_site_group=normalized_group,
    )
    resolved_message_types = _hub._normalize_ops_policy_digest_message_types(
        delivery_message_types if delivery_message_types is not None else list(existing.get("delivery_message_types") or []),
    )
    payload = {
        "schedule_id": normalized_id,
        "created_at": str(existing.get("created_at") or now_text),
        "updated_at": now_text,
        "period_type": normalized_period,
        "weekday": max(0, min(int(weekday), 6)),
        "hour": max(0, min(int(hour), 23)),
        "minute": max(0, min(int(minute), 59)),
        "enabled": bool(enabled),
        "auto_deliver": bool(auto_deliver),
        "delivery_template_id": template_id,
        "delivery_template_name": template_name,
        "delivery_site_group": normalized_group,
        "delivery_site_ids": resolved_site_ids,
        "delivery_site_names": resolved_site_names,
        "delivery_message_types": resolved_message_types,
        "last_run_at": str(existing.get("last_run_at") or ""),
        "next_run_at": _hub._now_text(
            _next_ops_policy_digest_schedule_run(
                normalized_period,
                max(0, min(int(hour), 23)),
                max(0, min(int(minute), 59)),
                weekday=max(0, min(int(weekday), 6)),
                now=current,
            )
        ),
        "last_report_id": str(existing.get("last_report_id") or ""),
        "last_status": str(existing.get("last_status") or "待执行"),
        "last_delivery_status": str(existing.get("last_delivery_status") or ""),
        "note": str(note or existing.get("note") or ""),
    }
    remaining = [row for row in rows if not (isinstance(row, dict) and str(row.get("schedule_id", "")) == normalized_id)]
    remaining.insert(0, payload)
    _write_policy_rows(root, "digest_schedules", remaining, limit=40)
    return OpsPolicyDigestScheduleRecord(**payload)


def _list_ops_policy_digest_schedules_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyDigestScheduleRecord]:
    records = _list_policy_records(project_root, "digest_schedules", OpsPolicyDigestScheduleRecord)
    return sorted(records, key=lambda item: item.updated_at or item.created_at, reverse=True)


def _run_due_ops_policy_digest_schedules_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPolicyDigestReport]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    rows = _read_policy_rows(root, "digest_schedules")
    generated: list[OpsPolicyDigestReport] = []
    dirty = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not bool(row.get("enabled", True)):
            continue
        next_run = _hub._parse_time(str(row.get("next_run_at", "") or ""))
        if next_run is not None and next_run > current:
            continue
        normalized_period = "daily" if str(row.get("period_type", "") or "").lower() in {"daily", "day", "日报"} else "weekly"
        auto_deliver = bool(row.get("auto_deliver", True))
        report = _generate_ops_policy_hit_digest_report_impl(
            project_root=root,
            period_type=normalized_period,
            anchor_time=current,
            schedule_id=str(row.get("schedule_id", "") or ""),
            auto_delivered=auto_deliver,
            delivered_at=_hub._now_text(current) if auto_deliver else "",
            delivery_template_id=str(row.get("delivery_template_id", "") or ""),
            delivery_template_name=str(row.get("delivery_template_name", "") or ""),
            delivery_site_group=str(row.get("delivery_site_group", "") or ""),
            delivery_site_ids=list(row.get("delivery_site_ids") or []),
            delivery_message_types=list(row.get("delivery_message_types") or []),
        )
        delivered_count = int(getattr(report, "delivered_message_count", 0) or 0)
        row["updated_at"] = _hub._now_text(current)
        row["last_run_at"] = _hub._now_text(current)
        row["next_run_at"] = _hub._now_text(
            _next_ops_policy_digest_schedule_run(
                normalized_period,
                int(row.get("hour", 9) or 9),
                int(row.get("minute", 0) or 0),
                weekday=int(row.get("weekday", 0) or 0),
                now=current,
            )
        )
        row["last_report_id"] = report.report_id
        row["delivery_template_name"] = report.delivery_template_name
        row["delivery_site_group"] = report.delivery_site_group
        row["delivery_site_ids"] = list(report.delivery_site_ids)
        row["delivery_site_names"] = list(report.delivery_site_names)
        row["delivery_message_types"] = list(report.delivery_message_types)
        label = "日报" if normalized_period == "daily" else "周报"
        row["last_status"] = f"已生成{label}"
        if auto_deliver:
            row["last_delivery_status"] = (
                f"已投递消息中心 {delivered_count} 条"
                if delivered_count
                else "已生成报告，但当前模板没有匹配到可投递消息"
            )
        else:
            row["last_delivery_status"] = "未启用自动投递"
        rows[index] = row
        generated.append(report)
        dirty = True
    if dirty:
        _write_policy_rows(root, "digest_schedules", rows, limit=40)
    if generated and any(item.auto_delivered for item in generated):
        _sync_ops_policy_inbox(project_root=root)
    return generated


__all__ = [
    "_save_ops_policy_digest_schedule_impl",
    "_list_ops_policy_digest_schedules_impl",
    "_run_due_ops_policy_digest_schedules_impl",
]
