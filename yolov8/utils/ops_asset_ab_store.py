from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

from yolov8.utils.model_artifacts import (
    UnifiedModelRecord,
    validation_record_primary_metric_value,
)
from yolov8.utils.ops_asset_ab_records import ModelABExperimentRecord
import yolov8.utils.ops_feature_hub as _hub


def _ab_index_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_governance_path(project_root)


def _load_ab_rows(project_root: str | Path | None = None) -> list[dict]:
    return [
        dict(item)
        for item in _hub._read_list_payload(
            _ab_index_path(project_root), "model_ab_experiments"
        )
        if isinstance(item, dict)
    ]


def _coerce_ab_record(payload: dict) -> ModelABExperimentRecord:
    allowed = {item.name for item in fields(ModelABExperimentRecord)}
    normalized = {
        key: value for key, value in dict(payload or {}).items() if key in allowed
    }
    return ModelABExperimentRecord(**normalized)


def _match_model_record(
    model_path: str, records: list[UnifiedModelRecord]
) -> UnifiedModelRecord | None:
    target = str(model_path or "").strip()
    if not target:
        return None
    target_name = Path(target).name.lower()
    for record in records:
        if target in {record.relative_path, str(record.absolute_path)}:
            return record
    for record in records:
        if record.name.lower() == target_name:
            return record
    return None


def _metric_value(record: UnifiedModelRecord | None, field_name: str) -> float:
    if record is None:
        return -1.0
    validation = record.best_validation or record.latest_validation
    if validation is None:
        return -1.0
    return float(getattr(validation, field_name, -1.0) or -1.0)


def _validation_count(record: UnifiedModelRecord | None) -> int:
    if record is None:
        return 0
    return len(record.validation_history)


def _dataset_path(record: UnifiedModelRecord | None) -> str:
    if record is None:
        return ""
    validation = record.latest_validation or record.best_validation
    if validation is None:
        return ""
    return str(validation.dataset_path or "")


def _ab_scope_text(site_name: str, camera_name: str) -> str:
    site_text = str(site_name or "").strip()
    camera_text = str(camera_name or "").strip()
    if site_text and camera_text:
        return f"{site_text} / {camera_text}"
    return site_text or camera_text or "全局"


def _persist_ab_record(
    record: ModelABExperimentRecord, *, project_root: str | Path | None = None
) -> ModelABExperimentRecord:
    rows = _load_ab_rows(project_root)
    payload = asdict(record)
    rows = [
        row
        for row in rows
        if str(row.get("experiment_id", "") or "") != str(record.experiment_id or "")
    ]
    rows.insert(0, payload)
    _hub._write_list_payload(
        _ab_index_path(project_root), "model_ab_experiments", rows[:200]
    )
    if record.json_path:
        _hub._write_json(Path(record.json_path), payload)
    return record


def _find_ab_record(
    experiment_id: str, *, project_root: str | Path | None = None
) -> ModelABExperimentRecord:
    normalized_id = str(experiment_id or "").strip()
    for row in _load_ab_rows(project_root):
        if str(row.get("experiment_id", "") or "") == normalized_id:
            return _coerce_ab_record(row)
    raise KeyError(f"未找到 A/B 灰度实验：{experiment_id}")


def _safe_pct_drop(baseline: float, candidate: float) -> float | None:
    if baseline <= 0 or candidate < 0:
        return None
    return max((baseline - candidate) / baseline * 100.0, 0.0)


def _safe_pct_increase(baseline: float, candidate: float) -> float | None:
    if candidate < 0:
        return None
    if baseline <= 0:
        return 100.0 if candidate > 0 else 0.0
    return max((candidate - baseline) / baseline * 100.0, 0.0)


def _primary_metric_snapshot(record: UnifiedModelRecord | None) -> tuple[str, float]:
    if record is None:
        return "mAP50", -1.0
    validation = record.best_validation or record.latest_validation
    if validation is None:
        return "mAP50", -1.0
    label = str(validation.primary_metric_label or "mAP50")
    return label, float(validation_record_primary_metric_value(validation))


def _format_primary_metric(metric_label: str, value: float) -> str:
    if value < 0:
        return f"{metric_label}：暂无"
    return f"{metric_label}：{value:.4f}"


__all__ = [
    "_ab_index_path",
    "_load_ab_rows",
    "_coerce_ab_record",
    "_match_model_record",
    "_metric_value",
    "_validation_count",
    "_dataset_path",
    "_ab_scope_text",
    "_persist_ab_record",
    "_find_ab_record",
    "_safe_pct_drop",
    "_safe_pct_increase",
    "_primary_metric_snapshot",
    "_format_primary_metric",
]
