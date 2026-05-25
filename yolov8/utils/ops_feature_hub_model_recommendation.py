"""Model recommendation helpers for the ops feature hub."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.model_artifacts import (
    ModelValidationRecord,
    UnifiedModelRecord,
    list_unified_models,
    normalize_model_task_type,
    validation_record_primary_metric_value,
)
from yolov8.utils.ops_feature_hub_compat_core import _parse_time, _same_dataset, _to_float
from yolov8.utils.ops_feature_hub_records import DatasetQualityRecord, ModelRecommendation

__all__ = [
    "_record_metric_score",
    "_record_metric_label",
    "_recency_bonus",
    "apply_model_recommendation",
    "_extract_class_metrics",
    "_metric_value",
    "recommend_model_for_dataset",
    "build_dataset_quality_leaderboard_text",
]

def _record_metric_score(record: ModelValidationRecord | None) -> float:
    if record is None:
        return 0.0
    return max(validation_record_primary_metric_value(record), 0.0)

def _record_metric_label(record: ModelValidationRecord | None) -> str:
    if record is None:
        return "主指标"
    return str(record.primary_metric_label or "mAP50")

def _recency_bonus(record: ModelValidationRecord | None, now: datetime | None = None) -> tuple[float, str]:
    checked = _parse_time(record.checked_at if record else "")
    if checked is None:
        return 0.0, ""
    reference = now or datetime.now()
    days = max((reference - checked).days, 0)
    if days <= 7:
        return 7.0, "最近 7 天内验证过"
    if days <= 30:
        return 5.0, "最近 30 天内验证过"
    if days <= 90:
        return 3.0, "最近 90 天内验证过"
    return 1.0, "存在历史验证记录但时间较久"

def apply_model_recommendation(config, recommendation: ModelRecommendation) -> str:
    """把推荐模型写入推理默认模型配置。"""
    if recommendation.record is None:
        raise ValueError("当前没有可应用的推荐模型")
    rel_path = recommendation.record.relative_path
    setter = getattr(config, "set_model_path", None)
    if callable(setter):
        setter(rel_path)
    else:
        config.set("prediction.model_path", rel_path)
    saver = getattr(config, "save", None)
    if callable(saver):
        saver()
    return rel_path

def _extract_class_metrics(metrics: dict[str, Any]) -> list[tuple[str, float]]:
    raw = (
        metrics.get("per_class")
        or metrics.get("class_metrics")
        or metrics.get("classes")
        or metrics.get("class_results")
        or {}
    )
    items: list[tuple[str, float]] = []
    if isinstance(raw, dict):
        iterator = raw.items()
    elif isinstance(raw, list):
        iterator = []
        for item in raw:
            if isinstance(item, dict):
                name = item.get("name", item.get("class", item.get("label", "")))
                iterator.append((name, item))
    else:
        iterator = []

    for name, value in iterator:
        if isinstance(value, dict):
            score = _to_float(
                value.get("mAP50", value.get("map50", value.get("precision", value.get("Precision", 0.0))))
            )
        else:
            score = _to_float(value)
        items.append((str(name), score))
    return [item for item in items if item[0]]

def _metric_value(metrics: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in metrics:
            return _to_float(metrics.get(key))
    return 0.0

def recommend_model_for_dataset(
    dataset_path: str | Path = "",
    task_type: str = "",
    *,
    config=None,
    project_root: str | Path | None = None,
    records: list[UnifiedModelRecord] | None = None,
    now: datetime | None = None,
) -> ModelRecommendation:
    normalized_task = normalize_model_task_type(task_type)
    model_records = records if records is not None else list_unified_models(config, project_root=project_root)
    if not model_records:
        return ModelRecommendation(
            None,
            reasons=["统一模型目录中还没有可推荐的模型。"],
            dataset_path=str(dataset_path or ""),
            task_type=normalized_task,
        )

    scored: list[tuple[float, UnifiedModelRecord, list[str]]] = []
    for record in model_records:
        reasons: list[str] = []
        match_history = [
            item
            for item in list(record.validation_history or [])
            if _same_dataset(getattr(item, "dataset_path", ""), dataset_path)
        ]
        picked_validation = max(match_history, key=_record_metric_score) if match_history else record.best_validation
        score = _record_metric_score(picked_validation) * 70.0

        if match_history:
            score += 15.0
            reasons.append("命中当前数据集的直接验证记录。")
        elif picked_validation is not None:
            reasons.append("使用该模型历史最佳验证记录参与推荐。")
        else:
            score += 10.0
            reasons.append("模型尚无验证记录，按默认基准纳入候选。")

        if normalized_task:
            if record.task_type == normalized_task:
                score += 8.0
                reasons.append("任务类型与当前目标一致。")
            elif record.task_type:
                score -= 5.0
                reasons.append("任务类型与当前目标不一致。")

        bonus, recency_reason = _recency_bonus(picked_validation, now=now)
        score += bonus
        if recency_reason:
            if bonus >= 7.0:
                reasons.append("最近 7 天内验证过。")
            elif bonus >= 5.0:
                reasons.append("最近 30 天内验证过。")
            elif bonus >= 3.0:
                reasons.append("最近 90 天内验证过。")
            else:
                reasons.append("存在历史验证记录。")

        if record.is_current_prediction:
            score += 3.0
            reasons.append("当前已经是推理默认模型。")
        if record.source_kind == "archived_training":
            score += 2.0
            reasons.append("模型来自已归档训练成果。")

        scored.append((score, record, reasons))

    scored.sort(
        key=lambda item: (
            -item[0],
            -(validation_record_primary_metric_value(item[1].best_validation) if item[1].best_validation else 0.0),
            item[1].name.lower(),
        )
    )
    score, record, reasons = scored[0]
    return ModelRecommendation(
        record=record,
        score=round(score, 2),
        reasons=reasons,
        dataset_path=str(dataset_path or ""),
        task_type=normalized_task,
    )

def build_dataset_quality_leaderboard_text(
    records: list[DatasetQualityRecord],
    *,
    limit: int = 5,
) -> str:
    if not records:
        return "数据集质量排行榜暂无记录。"
    lines = ["数据集质量排行榜："]
    for idx, record in enumerate(records[:limit], start=1):
        dataset_name = Path(str(record.image_dir or "")).name or str(record.dataset_key or "")
        lines.append(
            f"{idx}. {dataset_name} | 评分 {record.score:.1f} | 样本 {record.sample_count} | "
            f"错误 {record.errors} | 警告 {record.warnings}"
        )
    return "\n".join(lines)
