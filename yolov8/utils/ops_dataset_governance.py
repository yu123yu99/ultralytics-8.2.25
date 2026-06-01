"""Dataset governance task helpers."""

from __future__ import annotations

from types import SimpleNamespace

from yolov8.utils.ops_feature_hub_compat import (
    DatasetGovernanceTask,
    DatasetQualityRecord,
    Path,
    _DATASET_GOVERNANCE_FILE,
    _now_text,
    _ops_center_dir,
    _read_list_payload,
    _sha1_text,
    _write_list_payload,
    asdict,
)

__all__ = [
    "create_dataset_governance_tasks",
    "list_dataset_governance_tasks",
    "update_dataset_governance_task",
    "summarize_dataset_governance_tasks",
]

_COMPAT_NAMES = (
    "DatasetGovernanceTask",
    "DatasetQualityRecord",
    "Path",
    "_DATASET_GOVERNANCE_FILE",
    "_now_text",
    "_ops_center_dir",
    "_read_list_payload",
    "_sha1_text",
    "_write_list_payload",
    "asdict",
)


def _dataset_governance_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _DATASET_GOVERNANCE_FILE


def _safe_record_text(value: object, default: str) -> str:
    try:
        text = "" if value is None else str(value).strip()
    except Exception:
        text = ""
    return text or default


def _safe_non_negative_int(value: object) -> int:
    try:
        return max(int(value if value is not None else 0), 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _safe_long_tail_classes(value: object) -> list[str]:
    if isinstance(value, (list, tuple, set, frozenset)):
        items = value
    else:
        try:
            items = [value] if value else []
        except Exception:
            items = []
    cleaned: list[str] = []
    for item in items:
        text = _safe_record_text(item, "")
        if text:
            cleaned.append(text)
    return cleaned


def _safe_dataset_governance_record(record: DatasetQualityRecord) -> SimpleNamespace:
    dataset_key = _safe_record_text(getattr(record, "dataset_key", None), "dataset")
    image_dir = _safe_record_text(getattr(record, "image_dir", None), dataset_key)
    return SimpleNamespace(
        dataset_key=dataset_key,
        image_dir=image_dir,
        bad_images=_safe_non_negative_int(getattr(record, "bad_images", 0)),
        empty_labels=_safe_non_negative_int(getattr(record, "empty_labels", 0)),
        out_of_bounds_labels=_safe_non_negative_int(getattr(record, "out_of_bounds_labels", 0)),
        long_tail_classes=_safe_long_tail_classes(getattr(record, "long_tail_classes", [])),
    )


def create_dataset_governance_tasks(
    record: DatasetQualityRecord,
    *,
    project_root: str | Path | None = None,
) -> list[DatasetGovernanceTask]:
    record = _safe_dataset_governance_record(record)
    now_text = _now_text()
    dataset_name = Path(record.image_dir).parent.name or Path(record.image_dir).name or record.dataset_key
    candidates: list[tuple[str, str, str, str]] = []
    if record.bad_images:
        candidates.append(("清理坏图", "高", f"发现 {record.bad_images} 个坏图，建议生成清理清单并人工复核。", "bad_images"))
    if record.empty_labels:
        candidates.append(("修复空标签", "中", f"发现 {record.empty_labels} 个空标签，建议检查是否漏标或应移入负样本集。", "empty_labels"))
    if record.out_of_bounds_labels:
        candidates.append(("修复越界标签", "高", f"发现 {record.out_of_bounds_labels} 个越界标签，建议重新裁剪或修正标注框。", "out_of_bounds_labels"))
    if record.long_tail_classes:
        candidates.append(("补齐长尾类别", "中", f"长尾类别：{'、'.join(record.long_tail_classes[:12])}，建议进入主动学习补样。", "long_tail_classes"))
    if not candidates:
        candidates.append(("持续质量观察", "低", "当前质量风险较低，建议保留快照并持续观察趋势。", "quality_watch"))

    path = _dataset_governance_path(project_root)
    rows = _read_list_payload(path, "tasks")
    existing_ids = {str(row.get("task_id", "")) for row in rows if isinstance(row, dict)}
    created: list[DatasetGovernanceTask] = []
    for task_type, priority, suggestion, metric in candidates:
        task_id = f"govern_{record.dataset_key}_{_sha1_text(task_type + metric)[:8]}"
        if task_id in existing_ids:
            continue
        created_at = now_text
        task = DatasetGovernanceTask(
            task_id=task_id,
            dataset_key=record.dataset_key,
            dataset_name=dataset_name,
            task_type=task_type,
            priority=priority,
            created_at=created_at,
            updated_at=created_at,
            suggestion=suggestion,
            source_metric=metric,
        )
        rows.insert(0, asdict(task))
        created.append(task)
    _write_list_payload(path, "tasks", rows[:500])
    return created


def list_dataset_governance_tasks(
    *,
    project_root: str | Path | None = None,
    dataset_key: str | None = None,
) -> list[DatasetGovernanceTask]:
    records: list[DatasetGovernanceTask] = []
    dataset_key_text = _safe_record_text(dataset_key, "") if dataset_key is not None else ""
    for row in _read_list_payload(_dataset_governance_path(project_root), "tasks"):
        if not isinstance(row, dict):
            continue
        try:
            task = DatasetGovernanceTask(**row)
        except TypeError:
            continue
        if dataset_key_text and _safe_record_text(task.dataset_key, "") != dataset_key_text:
            continue
        records.append(task)
    return sorted(records, key=lambda item: item.created_at, reverse=True)


def update_dataset_governance_task(
    task_id: str,
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    suggestion: str | None = None,
) -> DatasetGovernanceTask:
    task_id_text = str(task_id or "").strip()
    if not task_id_text:
        raise ValueError("task_id must be a non-empty string")
    allowed = {"待处理", "处理中", "已完成", "已忽略"}
    status_text = str(status).strip() if status is not None else None
    if status_text is not None and status_text not in allowed:
        raise ValueError(f"不支持的治理任务状态: {status}")
    path = _dataset_governance_path(project_root)
    rows = _read_list_payload(path, "tasks")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("task_id", "")) != task_id_text:
            continue
        row["updated_at"] = _now_text()
        if status_text is not None:
            row["status"] = status_text
        if suggestion is not None:
            row["suggestion"] = suggestion
        rows[index] = row
        _write_list_payload(path, "tasks", rows)
        return DatasetGovernanceTask(**row)
    raise ValueError(f"未找到治理任务: {task_id}")


def summarize_dataset_governance_tasks(
    *,
    project_root: str | Path | None = None,
    dataset_key: str | None = None,
) -> dict[str, int]:
    summary = {"待处理": 0, "处理中": 0, "已完成": 0, "已忽略": 0}
    for task in list_dataset_governance_tasks(project_root=project_root, dataset_key=dataset_key):
        summary[task.status] = summary.get(task.status, 0) + 1
    summary["总数"] = sum(summary.values())
    return summary
