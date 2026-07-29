"""Schedule persistence and due-run handling for multi-site batch jobs."""

from __future__ import annotations

from importlib import import_module

from yolov8.utils.ops_multi_site_batch_shared import (
    Any,
    MultiSiteBatchQueueItem,
    MultiSiteBatchScheduleRecord,
    Path,
    _get_project_root,
    _list_records_from_index,
    _multi_site_batch_schedule_path,
    _next_daily_run,
    _normalize_batch_priority,
    _normalize_multi_site_batch_group,
    _normalize_multi_site_batch_task_type,
    _normalize_target_site_ids,
    _now_text,
    _parse_time,
    _read_list_payload,
    _write_list_payload,
    datetime,
    timedelta,
)

__all__ = [
    "save_multi_site_batch_schedule",
    "list_multi_site_batch_schedules",
    "delete_multi_site_batch_schedule",
    "run_due_multi_site_batch_schedules",
]


def _batch_api():
    return import_module("yolov8.utils.ops_feature_hub")

def save_multi_site_batch_schedule(
    task_type: str,
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "",
    site_group: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    hour: int = 2,
    minute: int = 0,
    enabled: bool = True,
    retry_limit: int = 1,
    retry_interval_minutes: int = 30,
    inspection_template: str = "delivery",
    include_weights: bool = True,
    validation_imgsz: int = 640,
    priority: int = 5,
    concurrency_key: str = "",
    resource_guard_enabled: bool = True,
    note: str = "",
) -> MultiSiteBatchScheduleRecord:
    """保存多站点批量任务排程。"""

    root = _get_project_root(project_root)
    now_dt = datetime.now()
    now_text = _now_text(now_dt)
    normalized_type = _normalize_multi_site_batch_task_type(task_type)
    group_text = _normalize_multi_site_batch_group(site_group)
    site_ids = _normalize_target_site_ids(target_site_ids)
    path = _multi_site_batch_schedule_path(root)
    rows = _read_list_payload(path, "schedules")
    target_row: dict[str, Any] | None = None
    target_index = -1
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if schedule_id and str(row.get("schedule_id", "")) == str(schedule_id):
            target_row = dict(row)
            target_index = index
            break
        if (
            not schedule_id
            and str(row.get("task_type", "")) == normalized_type
            and str(row.get("site_group", "")) == group_text
            and int(row.get("hour", -1) or -1) == max(0, min(int(hour), 23))
            and int(row.get("minute", -1) or -1) == max(0, min(int(minute), 59))
            and [str(item) for item in row.get("target_site_ids", []) if str(item).strip()] == site_ids
        ):
            target_row = dict(row)
            target_index = index
            break
    if target_row is None:
        target_row = {
            "schedule_id": schedule_id or f"multi_site_schedule_{normalized_type}_{now_dt.strftime('%Y%m%d_%H%M%S_%f')}",
            "created_at": now_text,
            "last_run_at": "",
            "last_status": "待执行",
            "last_queue_id": "",
            "total_runs": 0,
        }
        rows.insert(0, target_row)
        target_index = 0
    target_row.update(
        {
            "updated_at": now_text,
            "task_type": normalized_type,
            "site_group": group_text,
            "target_site_ids": site_ids,
            "hour": max(0, min(int(hour), 23)),
            "minute": max(0, min(int(minute), 59)),
            "enabled": bool(enabled),
            "retry_limit": max(int(retry_limit or 0), 0),
            "retry_interval_minutes": max(int(retry_interval_minutes or 1), 1),
            "inspection_template": str(inspection_template or "delivery"),
            "include_weights": bool(include_weights),
            "validation_imgsz": max(int(validation_imgsz or 640), 32),
            "priority": _normalize_batch_priority(priority),
            "concurrency_key": str(concurrency_key or ""),
            "resource_guard_enabled": bool(resource_guard_enabled),
            "note": str(note or ""),
            "next_run_at": _now_text(_next_daily_run(hour, minute, now_dt)) if enabled else "",
        }
    )
    rows[target_index] = target_row
    _write_list_payload(path, "schedules", rows[:300])
    return MultiSiteBatchScheduleRecord(**target_row)

def list_multi_site_batch_schedules(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[MultiSiteBatchScheduleRecord]:
    """读取多站点批量任务排程。"""

    records = _list_records_from_index(_multi_site_batch_schedule_path(project_root), "schedules", MultiSiteBatchScheduleRecord)
    if enabled_only:
        records = [item for item in records if item.enabled]
    return sorted(records, key=lambda item: item.next_run_at or item.updated_at)

def delete_multi_site_batch_schedule(
    schedule_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    """删除多站点批量任务排程。"""

    path = _multi_site_batch_schedule_path(project_root)
    rows = _read_list_payload(path, "schedules")
    new_rows = [row for row in rows if not isinstance(row, dict) or str(row.get("schedule_id", "")) != str(schedule_id)]
    if len(new_rows) == len(rows):
        return False
    _write_list_payload(path, "schedules", new_rows)
    return True

def run_due_multi_site_batch_schedules(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[MultiSiteBatchQueueItem]:
    """扫描到点的多站点批量任务排程并自动入队。"""

    root = _get_project_root(project_root)
    now_dt = now or datetime.now()
    now_text = _now_text(now_dt)
    path = _multi_site_batch_schedule_path(root)
    rows = _read_list_payload(path, "schedules")
    queued: list[MultiSiteBatchQueueItem] = []
    dirty = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not bool(row.get("enabled", True)):
            continue
        next_run_at = _parse_time(str(row.get("next_run_at", "") or ""))
        if next_run_at is not None and next_run_at > now_dt:
            continue
        queue_item = _batch_api().enqueue_multi_site_batch_queue_item(
            str(row.get("task_type", "") or ""),
            project_root=root,
            site_group=str(row.get("site_group", "") or ""),
            target_site_ids=[str(item) for item in row.get("target_site_ids", []) if str(item).strip()],
            scheduled_for=str(row.get("next_run_at", "") or now_text),
            note=str(row.get("note", "") or ""),
            source_schedule_id=str(row.get("schedule_id", "") or ""),
            inspection_template=str(row.get("inspection_template", "delivery") or "delivery"),
            include_weights=bool(row.get("include_weights", True)),
            validation_imgsz=int(row.get("validation_imgsz", 640) or 640),
            max_retries=int(row.get("retry_limit", 0) or 0),
            retry_interval_minutes=int(row.get("retry_interval_minutes", 30) or 30),
            priority=_normalize_batch_priority(row.get("priority", 5)),
            concurrency_key=str(row.get("concurrency_key", "") or ""),
            resource_guard_enabled=bool(row.get("resource_guard_enabled", True)),
        )
        row["updated_at"] = now_text
        row["last_queue_id"] = queue_item.queue_id
        row["last_status"] = "已入队"
        row["next_run_at"] = _now_text(_next_daily_run(int(row.get("hour", 2) or 2), int(row.get("minute", 0) or 0), now_dt + timedelta(minutes=1)))
        rows[index] = row
        queued.append(queue_item)
        dirty = True
    if dirty:
        _write_list_payload(path, "schedules", rows[:300])
    return queued
