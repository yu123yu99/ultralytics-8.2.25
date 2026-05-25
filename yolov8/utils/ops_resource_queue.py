"""Deferred resource queue helpers for training and validation tasks."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_camera_resource_runtime import check_training_resource_guard
from yolov8.utils.ops_feature_hub_compat_common import _now_text, _sha1_text
from yolov8.utils.ops_feature_hub_compat_paths import _ops_center_dir
from yolov8.utils.ops_feature_hub_compat_state import _read_list_payload, _write_list_payload
from yolov8.utils.ops_feature_hub_constants import _RESOURCE_QUEUE_FILE
from yolov8.utils.ops_feature_hub_records import ResourceGuardResult, ResourceQueueItem

__all__ = [
    "enqueue_resource_guard_task",
    "list_resource_queue_items",
    "update_resource_queue_item",
    "retry_ready_resource_queue",
]

_STATUS_WAITING = "等待资源"
_STATUS_RUNNING = "执行中"
_STATUS_SKIPPED = "已忽略"
_STATUS_DONE = "已完成"
_STATUS_FAILED = "失败"

_QUEUE_STATUS_CANONICAL = (
    _STATUS_WAITING,
    _STATUS_RUNNING,
    _STATUS_SKIPPED,
    _STATUS_DONE,
    _STATUS_FAILED,
)
_QUEUE_STATUS_ALIASES = {
    "资源等待": _STATUS_WAITING,
    "排队中": _STATUS_WAITING,
    "待执行": _STATUS_WAITING,
    "运行中": _STATUS_RUNNING,
    "处理中": _STATUS_RUNNING,
    "已跳过": _STATUS_SKIPPED,
    "完成": _STATUS_DONE,
    "异常": _STATUS_FAILED,
}


def _resource_queue_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _RESOURCE_QUEUE_FILE


def _legacy_status_variants(text: str) -> set[str]:
    variants = {text}
    for encoding in ("gbk", "gb18030"):
        for errors in ("replace", "ignore"):
            try:
                variants.add(text.encode("utf-8").decode(encoding, errors=errors))
            except Exception:
                continue
    return {item.strip() for item in variants if item}


def _build_status_repair_map() -> dict[str, str]:
    repair_map: dict[str, str] = {}
    for status in _QUEUE_STATUS_CANONICAL:
        for variant in _legacy_status_variants(status):
            repair_map[variant] = status
    for alias, status in _QUEUE_STATUS_ALIASES.items():
        for variant in _legacy_status_variants(alias):
            repair_map[variant] = status
    return repair_map


_QUEUE_STATUS_REPAIR_MAP = _build_status_repair_map()


def _normalize_queue_status_text(status: str) -> str:
    normalized = str(status or "").strip()
    return _QUEUE_STATUS_REPAIR_MAP.get(normalized, normalized)


def enqueue_resource_guard_task(
    task_type: str,
    payload: dict[str, Any],
    *,
    project_root: str | Path | None = None,
    issue: str = "",
) -> ResourceQueueItem:
    now_text = _now_text()
    normalized_type = str(task_type or "task").strip() or "task"
    fingerprint = _sha1_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + normalized_type)[:12]
    path = _resource_queue_path(project_root)
    rows = _read_list_payload(path, "queue")
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized_status = _normalize_queue_status_text(row.get("status", ""))
        if row.get("queue_id", "").endswith(fingerprint) and normalized_status in {_STATUS_WAITING, _STATUS_RUNNING}:
            row["updated_at"] = now_text
            row["last_issue"] = issue or row.get("last_issue", "")
            _write_list_payload(path, "queue", rows)
            normalized = dict(row)
            normalized["status"] = normalized_status
            return ResourceQueueItem(**normalized)
    item = ResourceQueueItem(
        queue_id=f"resource_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{fingerprint}",
        task_type=normalized_type,
        created_at=now_text,
        updated_at=now_text,
        payload=dict(payload or {}),
        last_issue=issue,
    )
    rows.insert(0, asdict(item))
    _write_list_payload(path, "queue", rows[:1000])
    return item


def list_resource_queue_items(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
) -> list[ResourceQueueItem]:
    normalized_filter = _normalize_queue_status_text(status) if status else ""
    records: list[ResourceQueueItem] = []
    for row in _read_list_payload(_resource_queue_path(project_root), "queue"):
        if not isinstance(row, dict):
            continue
        try:
            payload = dict(row)
            payload["status"] = _normalize_queue_status_text(payload.get("status", ""))
            item = ResourceQueueItem(**payload)
        except TypeError:
            continue
        if normalized_filter and item.status != normalized_filter:
            continue
        records.append(item)
    return sorted(records, key=lambda item: item.updated_at, reverse=True)


def update_resource_queue_item(
    queue_id: str,
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    last_issue: str | None = None,
    last_result: str | None = None,
    attempts_delta: int = 0,
) -> ResourceQueueItem:
    path = _resource_queue_path(project_root)
    rows = _read_list_payload(path, "queue")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("queue_id", "")) != str(queue_id):
            continue
        row["updated_at"] = _now_text()
        row["attempts"] = int(row.get("attempts", 0) or 0) + int(attempts_delta or 0)
        if status is not None:
            row["status"] = _normalize_queue_status_text(status)
        if last_issue is not None:
            row["last_issue"] = last_issue
        if last_result is not None:
            row["last_result"] = last_result
        rows[index] = row
        _write_list_payload(path, "queue", rows)
        normalized = dict(row)
        normalized["status"] = _normalize_queue_status_text(row.get("status", ""))
        return ResourceQueueItem(**normalized)
    raise ValueError(f"未找到资源排队任务：{queue_id}")


def retry_ready_resource_queue(
    executors: dict[str, Any],
    *,
    project_root: str | Path | None = None,
    guard: ResourceGuardResult | None = None,
) -> list[ResourceQueueItem]:
    guard_result = guard or check_training_resource_guard(project_root=project_root)
    waiting = list_resource_queue_items(project_root=project_root, status=_STATUS_WAITING)
    updated: list[ResourceQueueItem] = []
    if not guard_result.allowed:
        issue = "；".join(guard_result.issues[:3]) or "资源条件暂未满足"
        for item in waiting:
            updated.append(update_resource_queue_item(item.queue_id, project_root=project_root, last_issue=issue))
        return updated

    for item in waiting:
        executor = executors.get(item.task_type)
        if executor is None:
            updated.append(
                update_resource_queue_item(
                    item.queue_id,
                    project_root=project_root,
                    status=_STATUS_SKIPPED,
                    last_issue=f"未找到任务类型 {item.task_type} 的执行器",
                )
            )
            continue
        update_resource_queue_item(item.queue_id, project_root=project_root, status=_STATUS_RUNNING, attempts_delta=1)
        try:
            result = executor(item)
            updated.append(
                update_resource_queue_item(
                    item.queue_id,
                    project_root=project_root,
                    status=_STATUS_DONE,
                    last_result=str(result or _STATUS_DONE),
                    last_issue="",
                )
            )
        except Exception as exc:
            updated.append(
                update_resource_queue_item(
                    item.queue_id,
                    project_root=project_root,
                    status=_STATUS_WAITING,
                    last_issue=f"重试失败：{exc}",
                )
            )
    return updated
