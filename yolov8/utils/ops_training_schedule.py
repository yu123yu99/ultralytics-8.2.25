"""Training schedule and scheduled validation helpers."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    Path,
    TrainingScheduleRecord,
    _TRAINING_SCHEDULE_FILE,
    _get_project_root,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _sha1_text,
    _to_float,
    _write_list_payload,
    datetime,
    generate_validation_report_bundle,
    record_model_validation_result,
    resolve_project_path,
    timedelta,
    to_unified_relative_path,
)

__all__ = [
    "save_training_schedule",
    "list_training_schedule_records",
    "execute_scheduled_validation_job",
    "run_due_training_schedules",
]

_COMPAT_NAMES = (
    "Any",
    "Path",
    "TrainingScheduleRecord",
    "_TRAINING_SCHEDULE_FILE",
    "_get_project_root",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_sha1_text",
    "_to_float",
    "_write_list_payload",
    "datetime",
    "generate_validation_report_bundle",
    "record_model_validation_result",
    "resolve_project_path",
    "timedelta",
    "to_unified_relative_path",
)

def _schedule_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _TRAINING_SCHEDULE_FILE

def _next_schedule_run(hour: int, now: datetime | None = None) -> datetime:
    current = now or datetime.now()
    target = current.replace(hour=max(0, min(int(hour), 23)), minute=0, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return target

def _next_daily_run(hour: int, minute: int, now: datetime | None = None) -> datetime:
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

def save_training_schedule(
    task_type: str,
    dataset_path: str | Path,
    *,
    model_path: str | Path | None = None,
    hour: int = 2,
    enabled: bool = True,
    note: str = "",
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> TrainingScheduleRecord:
    now_dt = now or datetime.now()
    dataset_text = _normalize_path_text(dataset_path)
    model_text = _normalize_path_text(model_path)
    path = _schedule_path(project_root)
    rows = _read_list_payload(path, "schedules")
    existing_row = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        if (
            row.get("task_type") == task_type
            and row.get("dataset_path") == dataset_text
            and int(row.get("hour", -1)) == int(hour)
        ):
            existing_row = row
            break
    if existing_row is None:
        existing_row = {
            "schedule_id": f"schedule_{task_type}_{now_dt.strftime('%Y%m%d_%H%M%S')}_{_sha1_text(dataset_text)[:6]}",
            "created_at": _now_text(now_dt),
        }
        rows.insert(0, existing_row)
    existing_row.update(
        {
            "task_type": task_type,
            "dataset_path": dataset_text,
            "model_path": model_text,
            "hour": max(0, min(int(hour), 23)),
            "enabled": bool(enabled),
            "next_run_at": _now_text(_next_schedule_run(hour, now_dt)),
            "last_status": existing_row.get("last_status", "待执行"),
            "last_run_at": existing_row.get("last_run_at", ""),
            "note": note,
        }
    )
    _write_list_payload(path, "schedules", rows[:200])
    return TrainingScheduleRecord(**existing_row)

def list_training_schedule_records(
    *,
    project_root: str | Path | None = None,
) -> list[TrainingScheduleRecord]:
    rows = _read_list_payload(_schedule_path(project_root), "schedules")
    records: list[TrainingScheduleRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            records.append(TrainingScheduleRecord(**row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: item.next_run_at)

def execute_scheduled_validation_job(
    model_path: str | Path,
    dataset_path: str | Path,
    *,
    imgsz: int = 640,
    project_root: str | Path | None = None,
    validate_runner=None,
) -> dict[str, Any]:
    root = _get_project_root(project_root)
    resolved_model = resolve_project_path(model_path, root)
    if not resolved_model.is_file():
        raise FileNotFoundError(f"待验证模型不存在: {resolved_model}")

    dataset_text = str(dataset_path or "")
    relative_model_path = to_unified_relative_path(resolved_model, root)
    if callable(validate_runner):
        metrics = dict(validate_runner(str(resolved_model), dataset_text, int(imgsz)) or {})
    else:
        from ultralytics import YOLO
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        runner = YOLO(str(resolved_model))
        result = runner.val(
            data=dataset_text,
            imgsz=int(imgsz),
            device=device,
            verbose=False,
        )
        metrics = {
            "mAP50": _to_float(getattr(getattr(result, "box", None), "map50", 0.0)),
            "mAP50-95": _to_float(getattr(getattr(result, "box", None), "map", 0.0)),
            "Precision": _to_float(getattr(getattr(result, "box", None), "mp", 0.0)),
            "Recall": _to_float(getattr(getattr(result, "box", None), "mr", 0.0)),
        }

    record_model_validation_result(
        relative_model_path,
        dataset_text,
        metrics,
        project_root=root,
    )
    bundle = generate_validation_report_bundle(
        relative_model_path,
        dataset_text,
        metrics,
        project_root=root,
    )
    return {
        "model_path": relative_model_path,
        "dataset_path": dataset_text,
        "metrics": metrics,
        "bundle": bundle,
    }

def run_due_training_schedules(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    execute_train=None,
    execute_validate=None,
) -> list[TrainingScheduleRecord]:
    now_dt = now or datetime.now()
    now_text = _now_text(now_dt)
    path = _schedule_path(project_root)
    rows = _read_list_payload(path, "schedules")
    triggered: list[TrainingScheduleRecord] = []
    dirty = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not bool(row.get("enabled", True)):
            continue
        next_run_at = _parse_time(str(row.get("next_run_at", "") or ""))
        if next_run_at is not None and next_run_at > now_dt:
            continue
        record = TrainingScheduleRecord(**row)
        if record.task_type == "train":
            result = execute_train(record) if callable(execute_train) else "已提交夜间训练任务"
        else:
            result = execute_validate(record) if callable(execute_validate) else "已生成低峰验证提醒"
        row["last_run_at"] = now_text
        row["next_run_at"] = _now_text(_next_schedule_run(record.hour, now_dt + timedelta(minutes=1)))
        row["last_status"] = str(result or "已执行")
        rows[index] = row
        triggered.append(TrainingScheduleRecord(**row))
        dirty = True
    if dirty:
        _write_list_payload(path, "schedules", rows)
    return triggered
