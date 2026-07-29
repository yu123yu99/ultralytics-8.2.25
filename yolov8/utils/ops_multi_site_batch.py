"""Compatibility facade for multi-site batch scheduling, queueing, execution, and reporting."""

# Lazy ops delegates resolve private compatibility helpers from this facade.
# ruff: noqa: F401
from __future__ import annotations

from yolov8.utils.ops_multi_site_batch_execution import execute_multi_site_batch_task
from yolov8.utils.ops_multi_site_batch_queue import (
    build_multi_site_batch_calendar,
    enqueue_multi_site_batch_queue_item,
    list_multi_site_batch_queue_items,
    pause_multi_site_batch_queue_item,
    process_multi_site_batch_queue,
    resume_multi_site_batch_queue_item,
    run_multi_site_batch_scheduler_cycle,
    update_multi_site_batch_queue_item,
)
from yolov8.utils.ops_multi_site_batch_report import (
    build_multi_site_batch_report_summary,
    export_multi_site_batch_report_bundle,
    list_multi_site_batch_report_summaries,
)
from yolov8.utils.ops_multi_site_batch_schedule import (
    delete_multi_site_batch_schedule,
    list_multi_site_batch_schedules,
    run_due_multi_site_batch_schedules,
    save_multi_site_batch_schedule,
)
from yolov8.utils.ops_multi_site_batch_shared import (
    _classify_batch_failure,
    _collect_failure_categories_from_items,
    _get_nested_config_value,
    _normalize_batch_priority,
    _normalize_multi_site_batch_group,
    _normalize_multi_site_batch_task_type,
    _normalize_target_site_ids,
    _read_site_config_payload,
    _resolve_multi_site_target_sites,
    _resolve_site_dataset_path,
    _resolve_site_validation_model_path,
    list_multi_site_batch_tasks,
)

__all__ = [
    "list_multi_site_batch_tasks",
    "save_multi_site_batch_schedule",
    "list_multi_site_batch_schedules",
    "delete_multi_site_batch_schedule",
    "enqueue_multi_site_batch_queue_item",
    "list_multi_site_batch_queue_items",
    "update_multi_site_batch_queue_item",
    "run_due_multi_site_batch_schedules",
    "process_multi_site_batch_queue",
    "run_multi_site_batch_scheduler_cycle",
    "pause_multi_site_batch_queue_item",
    "resume_multi_site_batch_queue_item",
    "build_multi_site_batch_calendar",
    "execute_multi_site_batch_task",
    "list_multi_site_batch_report_summaries",
    "build_multi_site_batch_report_summary",
    "export_multi_site_batch_report_bundle",
]
