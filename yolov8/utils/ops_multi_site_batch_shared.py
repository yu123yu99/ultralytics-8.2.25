"""Shared helpers for multi-site batch scheduling and reporting."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    MultiSiteBatchCalendarEntry,
    MultiSiteBatchQueueItem,
    MultiSiteBatchReportExportBundle,
    MultiSiteBatchReportRow,
    MultiSiteBatchReportSummary,
    MultiSiteBatchScheduleRecord,
    MultiSiteBatchTaskItem,
    MultiSiteBatchTaskRecord,
    MultiSiteRegistrySite,
    Path,
    _get_project_root,
    _html_from_markdown,
    _list_records_from_index,
    _multi_site_batch_queue_path,
    _multi_site_batch_report_path,
    _multi_site_batch_schedule_path,
    _multi_site_batch_task_path,
    _next_daily_run,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _resolve_site_group_name,
    _sha1_text,
    _site_config_path,
    _sort_time_key,
    _to_float,
    _write_json,
    _write_list_payload,
    _write_pdf_report,
    asdict,
    check_training_resource_guard,
    create_site_backup_package,
    datetime,
    execute_scheduled_validation_job,
    json,
    list_multi_site_registry_sites,
    list_validation_report_records,
    run_field_inspection_template,
    shutil,
    sync_multi_site_configuration,
    timedelta,
    yaml,
)

_COMPAT_NAMES = (
    "Any",
    "MultiSiteBatchCalendarEntry",
    "MultiSiteBatchQueueItem",
    "MultiSiteBatchReportExportBundle",
    "MultiSiteBatchReportRow",
    "MultiSiteBatchReportSummary",
    "MultiSiteBatchScheduleRecord",
    "MultiSiteBatchTaskItem",
    "MultiSiteBatchTaskRecord",
    "MultiSiteRegistrySite",
    "Path",
    "_get_project_root",
    "_html_from_markdown",
    "_list_records_from_index",
    "_multi_site_batch_queue_path",
    "_multi_site_batch_report_path",
    "_multi_site_batch_schedule_path",
    "_multi_site_batch_task_path",
    "_next_daily_run",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_resolve_site_group_name",
    "_sha1_text",
    "_site_config_path",
    "_sort_time_key",
    "_to_float",
    "_write_json",
    "_write_list_payload",
    "_write_pdf_report",
    "asdict",
    "check_training_resource_guard",
    "create_site_backup_package",
    "datetime",
    "execute_scheduled_validation_job",
    "json",
    "list_multi_site_registry_sites",
    "list_validation_report_records",
    "run_field_inspection_template",
    "shutil",
    "sync_multi_site_configuration",
    "timedelta",
    "yaml",
)

_EXPORTED_COMPAT_NAMES = list(_COMPAT_NAMES)

def _read_site_config_payload(site_root: str | Path) -> dict[str, Any]:
    path = _site_config_path(site_root)
    if not path.is_file():
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}

def _get_nested_config_value(payload: dict[str, Any], *keys: str) -> str:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return ""
        current = current.get(key)
    return str(current or "").strip()

def _resolve_site_dataset_path(site_root: str | Path) -> str:
    payload = _read_site_config_payload(site_root)
    for key_path in (
        ("data", "dataset_path"),
        ("training", "data_config"),
        ("paths", "data_config"),
    ):
        value = _get_nested_config_value(payload, *key_path)
        if value:
            return value
    reports = list_validation_report_records(project_root=site_root, limit=1)
    if reports:
        return str(reports[0].dataset_path or "")
    return ""

def _resolve_site_validation_model_path(site_root: str | Path) -> str:
    payload = _read_site_config_payload(site_root)
    for key_path in (
        ("training", "model_path"),
        ("prediction", "model_path"),
        ("model", "paths", "default"),
    ):
        value = _get_nested_config_value(payload, *key_path)
        if value:
            return value
    reports = list_validation_report_records(project_root=site_root, limit=1)
    if reports:
        return str(reports[0].model_path or "")
    return ""

def _resolve_multi_site_target_sites(
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    enabled_only: bool = True,
) -> list[MultiSiteRegistrySite]:
    records = list_multi_site_registry_sites(project_root=project_root, enabled_only=enabled_only)
    wanted_ids = {str(item) for item in (target_site_ids or []) if str(item).strip()}
    group_text = str(site_group or "").strip()
    selected: list[MultiSiteRegistrySite] = []
    for item in records:
        if wanted_ids and item.site_id not in wanted_ids:
            continue
        if group_text and group_text not in {"全部站点", "全部分组"} and _resolve_site_group_name(item) != group_text:
            continue
        selected.append(item)
    return selected

def list_multi_site_batch_tasks(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteBatchTaskRecord]:
    """读取多站点批量任务中心记录。"""

    rows = _read_list_payload(_multi_site_batch_task_path(project_root), "tasks")
    records: list[MultiSiteBatchTaskRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        payload = dict(row)
        normalized_items: list[MultiSiteBatchTaskItem] = []
        for item in payload.get("items", []) or []:
            if isinstance(item, MultiSiteBatchTaskItem):
                normalized_items.append(item)
            elif isinstance(item, dict):
                try:
                    normalized_items.append(MultiSiteBatchTaskItem(**item))
                except TypeError:
                    continue
        payload["items"] = normalized_items
        try:
            records.append(MultiSiteBatchTaskRecord(**payload))
        except TypeError:
            continue
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def _normalize_multi_site_batch_task_type(task_type: str) -> str:
    normalized_type = str(task_type or "").strip().lower()
    if normalized_type not in {"sync", "inspection", "backup", "validate"}:
        raise ValueError("批量任务类型仅支持 sync / inspection / backup / validate。")
    return normalized_type

def _normalize_multi_site_batch_group(site_group: str) -> str:
    text = str(site_group or "").strip()
    return text or "全部站点"

def _normalize_target_site_ids(target_site_ids: list[str] | tuple[str, ...] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in target_site_ids or []:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result

def _normalize_batch_priority(priority: int | str | None) -> int:
    try:
        value = int(priority if priority is not None else 5)
    except (TypeError, ValueError):
        value = 5
    return max(1, min(value, 10))

def _classify_batch_failure(reason: str) -> tuple[str, list[str]]:
    text = str(reason or "").strip()
    lowered = text.lower()
    checks = [
        (("cuda", "显存", "内存", "磁盘", "resource", "资源"), "资源不足", ["建议等待低峰期自动重试，或先清理磁盘、释放显存后再执行。"]),
        (("timeout", "超时", "连接", "网络", "离线", "断流"), "站点连接", ["建议检查站点网络、摄像头流和远程目录权限。"]),
        (("permission", "权限", "拒绝访问", "access denied"), "权限不足", ["建议确认站点目录、模型文件和输出目录具备读写权限。"]),
        (("model", ".pt", "权重", "模型"), "模型配置", ["建议检查默认模型路径、模型文件完整性和任务类型是否匹配。"]),
        (("dataset", "yaml", "data", "数据集", "标签"), "数据集配置", ["建议检查数据集 YAML、图片标签路径和类别配置。"]),
    ]
    for keywords, category, suggestions in checks:
        if any(keyword in lowered or keyword in text for keyword in keywords):
            return category, suggestions
    if text:
        return "执行失败", ["建议打开批量任务报告查看单站点失败摘要，再按失败站点重试。"]
    return "未知失败", ["建议重新执行排程周期，并检查站点日志与批量任务报告。"]

def _collect_failure_categories_from_items(items: list[MultiSiteBatchTaskItem]) -> dict[str, int]:
    categories: dict[str, int] = {}
    for item in items:
        if str(getattr(item, "status", "") or "") != "失败":
            continue
        category, _suggestions = _classify_batch_failure(getattr(item, "summary", "") or getattr(item, "task_result", ""))
        categories[category] = categories.get(category, 0) + 1
    return categories

__all__ = [  # noqa: PLE0604 - validated composition of string-only export lists
    *_EXPORTED_COMPAT_NAMES,
    "_read_site_config_payload",
    "_get_nested_config_value",
    "_resolve_site_dataset_path",
    "_resolve_site_validation_model_path",
    "_resolve_multi_site_target_sites",
    "list_multi_site_batch_tasks",
    "_normalize_multi_site_batch_task_type",
    "_normalize_multi_site_batch_group",
    "_normalize_target_site_ids",
    "_normalize_batch_priority",
    "_classify_batch_failure",
    "_collect_failure_categories_from_items",
]
