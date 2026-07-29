"""Queue state management for multi-site batch jobs."""

from __future__ import annotations

from importlib import import_module

from yolov8.utils.ops_multi_site_batch_shared import (
    Any,
    MultiSiteBatchCalendarEntry,
    MultiSiteBatchQueueItem,
    Path,
    _classify_batch_failure,
    _get_project_root,
    _list_records_from_index,
    _multi_site_batch_queue_path,
    _multi_site_batch_schedule_path,
    _normalize_batch_priority,
    _normalize_multi_site_batch_group,
    _normalize_multi_site_batch_task_type,
    _normalize_target_site_ids,
    _now_text,
    _parse_time,
    _read_list_payload,
    _sha1_text,
    _sort_time_key,
    _write_list_payload,
    asdict,
    check_training_resource_guard,
    datetime,
    json,
    timedelta,
)

__all__ = [
    "enqueue_multi_site_batch_queue_item",
    "list_multi_site_batch_queue_items",
    "update_multi_site_batch_queue_item",
    "process_multi_site_batch_queue",
    "run_multi_site_batch_scheduler_cycle",
    "pause_multi_site_batch_queue_item",
    "resume_multi_site_batch_queue_item",
    "build_multi_site_batch_calendar",
]


def _batch_api():
    return import_module("yolov8.utils.ops_feature_hub")

def enqueue_multi_site_batch_queue_item(
    task_type: str,
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    scheduled_for: str = "",
    note: str = "",
    source_schedule_id: str = "",
    inspection_template: str = "delivery",
    include_weights: bool = True,
    validation_imgsz: int = 640,
    max_retries: int = 0,
    retry_interval_minutes: int = 30,
    priority: int = 5,
    concurrency_key: str = "",
    resource_guard_enabled: bool = True,
) -> MultiSiteBatchQueueItem:
    """把多站点批量任务放入执行队列。"""

    root = _get_project_root(project_root)
    normalized_type = _normalize_multi_site_batch_task_type(task_type)
    group_text = _normalize_multi_site_batch_group(site_group)
    site_ids = _normalize_target_site_ids(target_site_ids)
    scheduled_text = str(scheduled_for or _now_text()).strip() or _now_text()
    fingerprint = _sha1_text(
        json.dumps(
            {
                "task_type": normalized_type,
                "site_group": group_text,
                "target_site_ids": site_ids,
                "scheduled_for": scheduled_text[:16],
                "source_schedule_id": str(source_schedule_id or ""),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )[:12]
    path = _multi_site_batch_queue_path(root)
    rows = _read_list_payload(path, "queue")
    now_text = _now_text()
    active_statuses = {"排队中", "执行中", "待重试", "资源等待", "已暂停"}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("queue_id", "")).endswith(fingerprint) and str(row.get("status", "")) in active_statuses:
            row["updated_at"] = now_text
            row["priority"] = _normalize_batch_priority(priority)
            row["concurrency_key"] = str(concurrency_key or "")
            row["resource_guard_enabled"] = bool(resource_guard_enabled)
            _write_list_payload(path, "queue", rows[:1000])
            return MultiSiteBatchQueueItem(**row)
    item = MultiSiteBatchQueueItem(
        queue_id=f"multi_site_queue_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{fingerprint}",
        created_at=now_text,
        updated_at=now_text,
        scheduled_for=scheduled_text,
        task_type=normalized_type,
        site_group=group_text,
        target_site_ids=site_ids,
        max_retries=max(int(max_retries or 0), 0),
        retry_interval_minutes=max(int(retry_interval_minutes or 1), 1),
        next_retry_at=scheduled_text,
        note=str(note or ""),
        source_schedule_id=str(source_schedule_id or ""),
        priority=_normalize_batch_priority(priority),
        concurrency_key=str(concurrency_key or ""),
        resource_guard_enabled=bool(resource_guard_enabled),
    )
    payload = asdict(item)
    payload["inspection_template"] = str(inspection_template or "delivery")
    payload["include_weights"] = bool(include_weights)
    payload["validation_imgsz"] = max(int(validation_imgsz or 640), 32)
    rows.insert(0, payload)
    _write_list_payload(path, "queue", rows[:1000])
    return MultiSiteBatchQueueItem(**payload)

def list_multi_site_batch_queue_items(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    limit: int | None = None,
) -> list[MultiSiteBatchQueueItem]:
    """读取多站点批量任务队列。"""

    records = _list_records_from_index(_multi_site_batch_queue_path(project_root), "queue", MultiSiteBatchQueueItem)
    if status:
        records = [item for item in records if item.status == status]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records

def update_multi_site_batch_queue_item(
    queue_id: str,
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    attempts: int | None = None,
    next_retry_at: str | None = None,
    last_error: str | None = None,
    last_task_id: str | None = None,
    report_path: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    target_site_ids: list[str] | tuple[str, ...] | None = None,
) -> MultiSiteBatchQueueItem:
    """更新多站点批量任务队列项。"""

    path = _multi_site_batch_queue_path(project_root)
    rows = _read_list_payload(path, "queue")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("queue_id", "")) != str(queue_id):
            continue
        row["updated_at"] = _now_text()
        if status is not None:
            row["status"] = str(status)
        if attempts is not None:
            row["attempts"] = int(attempts)
        if next_retry_at is not None:
            row["next_retry_at"] = str(next_retry_at)
        if last_error is not None:
            row["last_error"] = str(last_error)
        if last_task_id is not None:
            row["last_task_id"] = str(last_task_id)
        if report_path is not None:
            row["report_path"] = str(report_path)
        if started_at is not None:
            row["started_at"] = str(started_at)
        if finished_at is not None:
            row["finished_at"] = str(finished_at)
        if target_site_ids is not None:
            row["target_site_ids"] = _normalize_target_site_ids(target_site_ids)
        rows[index] = row
        _write_list_payload(path, "queue", rows[:1000])
        return MultiSiteBatchQueueItem(**row)
    raise ValueError(f"未找到多站点批量任务队列项 {queue_id}")

def process_multi_site_batch_queue(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    validate_runner=None,
    concurrency_limit: int = 1,
    resource_guard=None,
) -> list[MultiSiteBatchQueueItem]:
    """执行队列中的多站点批量任务，并在失败时按策略重试。"""

    root = _get_project_root(project_root)
    now_dt = now or datetime.now()
    path = _multi_site_batch_queue_path(root)
    schedule_path = _multi_site_batch_schedule_path(root)
    queue_rows = _read_list_payload(path, "queue")
    schedule_rows = _read_list_payload(schedule_path, "schedules")
    updated_records: list[MultiSiteBatchQueueItem] = []
    schedule_map = {
        str(row.get("schedule_id", "")): index
        for index, row in enumerate(schedule_rows)
        if isinstance(row, dict) and str(row.get("schedule_id", "")).strip()
    }
    dirty_queue = False
    dirty_schedule = False
    due_rows: list[tuple[int, dict[str, Any]]] = []
    for index, row in enumerate(queue_rows):
        if not isinstance(row, dict):
            continue
        if bool(row.get("paused", False)):
            continue
        if str(row.get("status", "") or "") not in {"排队中", "待重试", "资源等待"}:
            continue
        next_retry_dt = _parse_time(str(row.get("next_retry_at", "") or ""))
        if next_retry_dt is not None and next_retry_dt > now_dt:
            continue
        scheduled_dt = _parse_time(str(row.get("scheduled_for", "") or "")) or datetime.min
        if scheduled_dt > now_dt and str(row.get("status", "") or "") == "排队中":
            continue
        due_rows.append((index, row))
    due_rows.sort(
        key=lambda pair: (
            _normalize_batch_priority(pair[1].get("priority", 5)),
            _sort_time_key(str(pair[1].get("scheduled_for", "") or pair[1].get("next_retry_at", "") or "")),
            str(pair[1].get("queue_id", "")),
        )
    )
    processed_count = 0
    seen_concurrency_keys: set[str] = set()
    max_to_process = max(int(concurrency_limit or 1), 1)
    for index, row in due_rows:
        concurrency_key = str(row.get("concurrency_key", "") or row.get("task_type", "") or "").strip()
        if concurrency_key and concurrency_key in seen_concurrency_keys:
            continue
        if processed_count >= max_to_process:
            break
        if concurrency_key:
            seen_concurrency_keys.add(concurrency_key)
        if bool(row.get("resource_guard_enabled", True)):
            guard_result = resource_guard(root, row) if callable(resource_guard) else check_training_resource_guard(project_root=root)
            guard_allowed = bool(guard_result.get("allowed", False)) if isinstance(guard_result, dict) else bool(getattr(guard_result, "allowed", False))
            guard_issues = guard_result.get("issues", []) if isinstance(guard_result, dict) else getattr(guard_result, "issues", [])
            if not guard_allowed:
                issues = [str(item) for item in guard_issues or []]
                category, suggestions = _classify_batch_failure("；".join(issues) or "资源检查未通过")
                row["status"] = "资源等待"
                row["updated_at"] = _now_text(now_dt)
                row["resource_guard_status"] = "未通过"
                row["resource_guard_issues"] = issues
                row["failure_category"] = category
                row["failure_suggestions"] = suggestions
                row["last_error"] = "执行前资源检查未通过：" + ("；".join(issues) if issues else "请稍后重试")
                row["next_retry_at"] = _now_text(now_dt + timedelta(minutes=int(row.get("retry_interval_minutes", 30) or 30)))
                queue_rows[index] = row
                updated_records.append(MultiSiteBatchQueueItem(**row))
                dirty_queue = True
                processed_count += 1
                continue
            row["resource_guard_status"] = "已通过"
            row["resource_guard_issues"] = []
        attempts = int(row.get("attempts", 0) or 0) + 1
        row["status"] = "执行中"
        row["attempts"] = attempts
        row["started_at"] = _now_text(now_dt)
        row["updated_at"] = _now_text(now_dt)
        dirty_queue = True
        try:
            record = _batch_api().execute_multi_site_batch_task(
                str(row.get("task_type", "") or ""),
                project_root=root,
                site_group=str(row.get("site_group", "") or ""),
                target_site_ids=[str(item) for item in row.get("target_site_ids", []) if str(item).strip()],
                note=str(row.get("note", "") or ""),
                inspection_template=str(row.get("inspection_template", "delivery") or "delivery"),
                include_weights=bool(row.get("include_weights", True)),
                validation_imgsz=int(row.get("validation_imgsz", 640) or 640),
                source_schedule_id=str(row.get("source_schedule_id", "") or ""),
                source_queue_id=str(row.get("queue_id", "") or ""),
                attempt_index=attempts,
                validate_runner=validate_runner,
            )
            row["last_task_id"] = record.task_id
            row["report_path"] = record.report_path
            row["finished_at"] = record.finished_at or _now_text()
            failed_site_ids = [item.site_id for item in record.items if str(item.status) == "失败"]
            row["failure_category"] = ""
            row["failure_suggestions"] = []
            if failed_site_ids:
                category, suggestions = _classify_batch_failure(
                    next((item.summary or item.task_result for item in record.items if str(item.status) == "失败"), "")
                )
                row["failure_category"] = category
                row["failure_suggestions"] = suggestions
            if failed_site_ids and attempts <= int(row.get("max_retries", 0) or 0):
                row["status"] = "待重试"
                row["last_error"] = f"仍有 {record.failed_count} 个站点失败，等待自动重试"
                row["next_retry_at"] = _now_text(now_dt + timedelta(minutes=int(row.get("retry_interval_minutes", 30) or 30)))
                row["target_site_ids"] = failed_site_ids
            elif failed_site_ids:
                row["status"] = "失败"
                row["last_error"] = f"共有 {record.failed_count} 个站点失败，已达到最大重试次数"
            else:
                row["status"] = "已完成"
                row["last_error"] = ""
                row["next_retry_at"] = ""
            schedule_id = str(row.get("source_schedule_id", "") or "")
            if schedule_id and schedule_id in schedule_map:
                schedule_row = schedule_rows[schedule_map[schedule_id]]
                if isinstance(schedule_row, dict):
                    schedule_row["updated_at"] = _now_text()
                    schedule_row["last_run_at"] = record.finished_at or _now_text()
                    schedule_row["last_status"] = row["status"]
                    schedule_row["last_queue_id"] = str(row.get("queue_id", "") or "")
                    schedule_row["total_runs"] = int(schedule_row.get("total_runs", 0) or 0) + 1
                    schedule_rows[schedule_map[schedule_id]] = schedule_row
                    dirty_schedule = True
        except Exception as exc:
            row["finished_at"] = _now_text()
            category, suggestions = _classify_batch_failure(str(exc))
            row["failure_category"] = category
            row["failure_suggestions"] = suggestions
            if attempts <= int(row.get("max_retries", 0) or 0):
                row["status"] = "待重试"
                row["last_error"] = str(exc)
                row["next_retry_at"] = _now_text(now_dt + timedelta(minutes=int(row.get("retry_interval_minutes", 30) or 30)))
            else:
                row["status"] = "失败"
                row["last_error"] = str(exc)
            schedule_id = str(row.get("source_schedule_id", "") or "")
            if schedule_id and schedule_id in schedule_map:
                schedule_row = schedule_rows[schedule_map[schedule_id]]
                if isinstance(schedule_row, dict):
                    schedule_row["updated_at"] = _now_text()
                    schedule_row["last_run_at"] = row["finished_at"]
                    schedule_row["last_status"] = row["status"]
                    schedule_row["last_queue_id"] = str(row.get("queue_id", "") or "")
                    schedule_row["total_runs"] = int(schedule_row.get("total_runs", 0) or 0) + 1
                    schedule_rows[schedule_map[schedule_id]] = schedule_row
                    dirty_schedule = True
        queue_rows[index] = row
        updated_records.append(MultiSiteBatchQueueItem(**row))
        processed_count += 1
    if dirty_queue:
        _write_list_payload(path, "queue", queue_rows[:1000])
    if dirty_schedule:
        _write_list_payload(schedule_path, "schedules", schedule_rows[:300])
    return updated_records

def run_multi_site_batch_scheduler_cycle(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    validate_runner=None,
    concurrency_limit: int = 1,
    resource_guard=None,
) -> dict[str, list[Any]]:
    """执行一次多站点批量任务排程周期：到点入队并尝试处理队列。"""

    from yolov8.utils.ops_multi_site_batch_schedule import run_due_multi_site_batch_schedules

    root = _get_project_root(project_root)
    queued = run_due_multi_site_batch_schedules(project_root=root, now=now)
    processed = process_multi_site_batch_queue(
        project_root=root,
        now=now,
        validate_runner=validate_runner,
        concurrency_limit=concurrency_limit,
        resource_guard=resource_guard,
    )
    return {"queued": queued, "processed": processed}

def pause_multi_site_batch_queue_item(
    queue_id: str,
    *,
    project_root: str | Path | None = None,
    reason: str = "人工暂停",
) -> MultiSiteBatchQueueItem:
    """暂停多站点批量任务队列项。"""

    path = _multi_site_batch_queue_path(project_root)
    rows = _read_list_payload(path, "queue")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("queue_id", "")) != str(queue_id):
            continue
        row["paused"] = True
        row["paused_reason"] = str(reason or "人工暂停")
        row["status"] = "已暂停"
        row["updated_at"] = _now_text()
        rows[index] = row
        _write_list_payload(path, "queue", rows[:1000])
        return MultiSiteBatchQueueItem(**row)
    raise ValueError(f"未找到多站点批量任务队列项 {queue_id}")

def resume_multi_site_batch_queue_item(
    queue_id: str,
    *,
    project_root: str | Path | None = None,
) -> MultiSiteBatchQueueItem:
    """恢复多站点批量任务队列项。"""

    path = _multi_site_batch_queue_path(project_root)
    rows = _read_list_payload(path, "queue")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("queue_id", "")) != str(queue_id):
            continue
        row["paused"] = False
        row["paused_reason"] = ""
        if str(row.get("status", "") or "") == "已暂停":
            row["status"] = "待重试" if int(row.get("attempts", 0) or 0) else "排队中"
        row["updated_at"] = _now_text()
        rows[index] = row
        _write_list_payload(path, "queue", rows[:1000])
        return MultiSiteBatchQueueItem(**row)
    raise ValueError(f"未找到多站点批量任务队列项 {queue_id}")

def build_multi_site_batch_calendar(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
    site_group: str = "",
) -> list[MultiSiteBatchCalendarEntry]:
    """把排程、队列和历史执行记录整理成批量任务日历入口。"""

    root = _get_project_root(project_root)
    now_dt = datetime.now()
    end_dt = now_dt + timedelta(days=max(int(days or 30), 1))
    group_text = str(site_group or "").strip()
    entries: list[MultiSiteBatchCalendarEntry] = []

    def add_entry(
        *,
        entry_id: str,
        when_text: str,
        entry_type: str,
        title: str,
        status: str = "",
        group_name: str = "",
        task_type: str = "",
        reference_id: str = "",
        report_path: str = "",
        priority: int = 5,
        color_hint: str = "",
    ) -> None:
        when_dt = _parse_time(when_text)
        if when_dt is None:
            return
        if when_dt < now_dt - timedelta(days=max(int(days or 30), 1)) or when_dt > end_dt:
            return
        if group_text and group_text not in {"全部站点", "全部分组"} and group_name != group_text:
            return
        entries.append(
            MultiSiteBatchCalendarEntry(
                entry_id=entry_id,
                date_label=when_dt.strftime("%Y-%m-%d"),
                time_label=when_dt.strftime("%H:%M"),
                entry_type=entry_type,
                title=title,
                status=status,
                site_group=group_name,
                task_type=task_type,
                reference_id=reference_id,
                report_path=report_path,
                priority=_normalize_batch_priority(priority),
                color_hint=color_hint,
            )
        )

    for schedule in _batch_api().list_multi_site_batch_schedules(project_root=root):
        add_entry(
            entry_id=f"schedule_{schedule.schedule_id}",
            when_text=schedule.next_run_at,
            entry_type="未来排程",
            title=f"{schedule.task_type} / {schedule.site_group}",
            status="启用" if schedule.enabled else "停用",
            group_name=schedule.site_group,
            task_type=schedule.task_type,
            reference_id=schedule.schedule_id,
            priority=schedule.priority,
            color_hint="#00E5FF",
        )
    for item in _batch_api().list_multi_site_batch_queue_items(project_root=root, limit=500):
        when_text = item.next_retry_at or item.scheduled_for
        add_entry(
            entry_id=f"queue_{item.queue_id}",
            when_text=when_text,
            entry_type="队列/重试",
            title=f"{item.task_type} / {item.status}",
            status=item.status,
            group_name=item.site_group,
            task_type=item.task_type,
            reference_id=item.queue_id,
            report_path=item.report_path,
            priority=item.priority,
            color_hint="#F59E0B" if item.status in {"待重试", "资源等待"} else "#22C55E",
        )
    for task in _batch_api().list_multi_site_batch_tasks(project_root=root, limit=500):
        add_entry(
            entry_id=f"task_{task.task_id}",
            when_text=task.created_at,
            entry_type="历史执行",
            title=f"{task.task_type} / 成功 {task.success_count} 失败 {task.failed_count}",
            status="有失败" if task.failed_count else "已完成",
            group_name=task.site_group,
            task_type=task.task_type,
            reference_id=task.task_id,
            report_path=task.report_path,
            priority=5,
            color_hint="#EF4444" if task.failed_count else "#22C55E",
        )
    return sorted(entries, key=lambda item: (item.date_label, item.time_label, item.priority, item.entry_type))
