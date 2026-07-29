from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from yolov8.utils.model_artifacts import UnifiedModelRecord, list_unified_models
from yolov8.utils.ops_asset_ab_records import ModelABExperimentRecord
from yolov8.utils.ops_asset_ab_store import (
    _ab_scope_text,
    _dataset_path,
    _format_primary_metric,
    _match_model_record,
    _metric_value,
    _persist_ab_record,
    _primary_metric_snapshot,
    _validation_count,
)
import yolov8.utils.ops_feature_hub as _hub


def _create_model_ab_experiment_legacy(
    candidate_model_path: str,
    *,
    baseline_model_path: str = "",
    site_name: str = "",
    camera_name: str = "",
    traffic_ratio: int = 50,
    task_type: str = "",
    dataset_path: str = "",
    records: list[UnifiedModelRecord] | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    root = _hub._get_project_root(project_root)
    all_records = list(records or list_unified_models(project_root=root))
    candidate_record = _match_model_record(candidate_model_path, all_records)
    baseline_record = _match_model_record(baseline_model_path, all_records)
    if candidate_record is None:
        raise ValueError("候选模型不存在，无法生成 A/B 灰度实验。")
    if baseline_record is None:
        raise ValueError("基线模型不存在，无法生成 A/B 灰度实验。")
    if candidate_record.relative_path == baseline_record.relative_path:
        raise ValueError("候选模型与基线模型相同，无需生成 A/B 灰度实验。")

    normalized_ratio = max(1, min(int(traffic_ratio or 50), 100))
    baseline_map50 = _metric_value(baseline_record, "map50")
    candidate_map50 = _metric_value(candidate_record, "map50")
    baseline_precision = _metric_value(baseline_record, "precision")
    candidate_precision = _metric_value(candidate_record, "precision")
    baseline_recall = _metric_value(baseline_record, "recall")
    candidate_recall = _metric_value(candidate_record, "recall")
    resolved_dataset = str(
        dataset_path
        or _dataset_path(candidate_record)
        or _dataset_path(baseline_record)
        or ""
    )
    resolved_task = str(
        task_type or candidate_record.task_type or baseline_record.task_type or ""
    )
    map_delta = (
        candidate_map50 - baseline_map50
        if baseline_map50 >= 0 and candidate_map50 >= 0
        else None
    )
    precision_delta = (
        candidate_precision - baseline_precision
        if baseline_precision >= 0 and candidate_precision >= 0
        else None
    )
    recall_delta = (
        candidate_recall - baseline_recall
        if baseline_recall >= 0 and candidate_recall >= 0
        else None
    )

    if candidate_map50 < 0:
        recommendation = "先验证后试验"
        summary = f"候选模型 {candidate_record.name} 还没有可用验证结果，建议先完成验证，再做 A/B 灰度试验。"
    elif baseline_map50 < 0:
        recommendation = "建议小流量试验"
        summary = f"基线模型 {baseline_record.name} 缺少验证结果，建议先用 {normalized_ratio}% 流量在现场做小流量观察。"
    elif (
        map_delta is not None
        and map_delta >= 0.02
        and (precision_delta or 0.0) >= -0.01
        and (recall_delta or 0.0) >= -0.01
    ):
        recommendation = "建议优先灰度"
        summary = f"候选模型相比基线 mAP50 提升 {map_delta:+.4f}，建议在 {_ab_scope_text(site_name, camera_name)} 先做 {normalized_ratio}% 流量灰度。"
    elif map_delta is not None and map_delta <= -0.01:
        recommendation = "暂不建议切换"
        summary = (
            f"候选模型相比基线 mAP50 下降 {map_delta:+.4f}，不建议直接切换默认模型。"
        )
    else:
        recommendation = "建议小流量试验"
        summary = f"候选模型与基线模型差异有限，建议在 {_ab_scope_text(site_name, camera_name)} 使用 {normalized_ratio}% 流量并行观察。"

    suggestions = [
        f"试验范围：{_ab_scope_text(site_name, camera_name)}，建议候选模型流量占比 {normalized_ratio}%。",
        f"目标数据集：{resolved_dataset or '未指定'}，任务类型：{resolved_task or '未指定'}。",
        f"基线验证 {_validation_count(baseline_record)} 次，候选验证 {_validation_count(candidate_record)} 次。",
    ]
    if candidate_map50 < 0:
        suggestions.append(
            "候选模型暂时没有验证指标，建议先到模型验证页完成一次验证再决定是否灰度。"
        )
    elif map_delta is not None and map_delta > 0:
        suggestions.append(
            "候选模型离线指标更优，建议重点观察现场告警量、FPS 和误报率。"
        )
    else:
        suggestions.append(
            "若现场稳定性比离线指标更重要，建议优先选择低风险站点做试验。"
        )

    experiment_id = f"model_ab_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(candidate_record.relative_path + baseline_record.relative_path)[:6]}"
    report_dir = _hub._ops_center_dir(root) / "model_ab_experiments"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{experiment_id}.md"
    json_path = report_dir / f"{experiment_id}.json"
    record = ModelABExperimentRecord(
        experiment_id=experiment_id,
        created_at=_hub._now_text(),
        baseline_model_path=baseline_record.relative_path,
        baseline_model_name=baseline_record.name,
        candidate_model_path=candidate_record.relative_path,
        candidate_model_name=candidate_record.name,
        site_name=str(site_name or "").strip(),
        camera_name=str(camera_name or "").strip(),
        traffic_ratio=normalized_ratio,
        task_type=resolved_task,
        dataset_path=resolved_dataset,
        baseline_map50=baseline_map50,
        candidate_map50=candidate_map50,
        baseline_precision=baseline_precision,
        candidate_precision=candidate_precision,
        baseline_recall=baseline_recall,
        candidate_recall=candidate_recall,
        baseline_validation_count=_validation_count(baseline_record),
        candidate_validation_count=_validation_count(candidate_record),
        recommendation=recommendation,
        summary=summary,
        suggestions=suggestions,
        report_path=str(report_path),
        json_path=str(json_path),
    )
    report_lines = [
        "# 模型 A/B 灰度实验方案",
        "",
        f"- 创建时间：{record.created_at}",
        f"- 基线模型：{record.baseline_model_name}",
        f"- 候选模型：{record.candidate_model_name}",
        f"- 试验范围：{_ab_scope_text(record.site_name, record.camera_name)}",
        f"- 候选流量：{record.traffic_ratio}%",
        f"- 推荐结论：{record.recommendation}",
        "",
        "## 离线指标",
        f"- 基线 mAP50：{record.baseline_map50:.4f}"
        if record.baseline_map50 >= 0
        else "- 基线 mAP50：暂无",
        f"- 候选 mAP50：{record.candidate_map50:.4f}"
        if record.candidate_map50 >= 0
        else "- 候选 mAP50：暂无",
        f"- 基线 Precision：{record.baseline_precision:.4f}"
        if record.baseline_precision >= 0
        else "- 基线 Precision：暂无",
        f"- 候选 Precision：{record.candidate_precision:.4f}"
        if record.candidate_precision >= 0
        else "- 候选 Precision：暂无",
        f"- 基线 Recall：{record.baseline_recall:.4f}"
        if record.baseline_recall >= 0
        else "- 基线 Recall：暂无",
        f"- 候选 Recall：{record.candidate_recall:.4f}"
        if record.candidate_recall >= 0
        else "- 候选 Recall：暂无",
        "",
        "## 建议",
        *[f"- {item}" for item in record.suggestions],
    ]
    report_path.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
    _hub._write_json(json_path, asdict(record))
    _persist_ab_record(record, project_root=root)
    return record


def create_model_ab_experiment(
    candidate_model_path: str,
    *,
    baseline_model_path: str = "",
    site_name: str = "",
    camera_name: str = "",
    traffic_ratio: int = 50,
    task_type: str = "",
    dataset_path: str = "",
    records: list[UnifiedModelRecord] | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    root = _hub._get_project_root(project_root)
    all_records = list(records or list_unified_models(project_root=root))
    candidate_record = _match_model_record(candidate_model_path, all_records)
    baseline_record = _match_model_record(baseline_model_path, all_records)
    if candidate_record is None:
        raise ValueError("候选模型不存在，无法生成 A/B 灰度实验。")
    if baseline_record is None:
        raise ValueError("基线模型不存在，无法生成 A/B 灰度实验。")
    if candidate_record.relative_path == baseline_record.relative_path:
        raise ValueError("候选模型与基线模型相同，无需生成 A/B 灰度实验。")

    normalized_ratio = max(1, min(int(traffic_ratio or 50), 100))
    baseline_primary_label, baseline_primary_metric = _primary_metric_snapshot(
        baseline_record
    )
    candidate_primary_label, candidate_primary_metric = _primary_metric_snapshot(
        candidate_record
    )
    primary_metric_label = (
        candidate_primary_label
        if candidate_primary_metric >= 0
        else baseline_primary_label
    )
    baseline_map50 = _metric_value(baseline_record, "map50")
    candidate_map50 = _metric_value(candidate_record, "map50")
    baseline_precision = _metric_value(baseline_record, "precision")
    candidate_precision = _metric_value(candidate_record, "precision")
    baseline_recall = _metric_value(baseline_record, "recall")
    candidate_recall = _metric_value(candidate_record, "recall")
    resolved_dataset = str(
        dataset_path
        or _dataset_path(candidate_record)
        or _dataset_path(baseline_record)
        or ""
    )
    resolved_task = str(
        task_type or candidate_record.task_type or baseline_record.task_type or ""
    )
    primary_delta = (
        candidate_primary_metric - baseline_primary_metric
        if baseline_primary_metric >= 0 and candidate_primary_metric >= 0
        else None
    )
    precision_delta = (
        candidate_precision - baseline_precision
        if baseline_precision >= 0 and candidate_precision >= 0
        else None
    )
    recall_delta = (
        candidate_recall - baseline_recall
        if baseline_recall >= 0 and candidate_recall >= 0
        else None
    )

    if candidate_primary_metric < 0:
        recommendation = "先验证后试验"
        summary = f"候选模型 {candidate_record.name} 还没有可用验证结果，建议先完成验证，再做 A/B 灰度试验。"
    elif baseline_primary_metric < 0:
        recommendation = "建议小流量试验"
        summary = f"基线模型 {baseline_record.name} 缺少验证结果，建议先用 {normalized_ratio}% 流量在现场做小流量观察。"
    elif (
        primary_delta is not None
        and primary_delta >= 0.01
        and (precision_delta or 0.0) >= -0.01
        and (recall_delta or 0.0) >= -0.01
    ):
        recommendation = "建议优先灰度"
        summary = (
            f"候选模型相对基线 {primary_metric_label} 提升 {primary_delta:+.4f}，"
            f"建议在 {_ab_scope_text(site_name, camera_name)} 先做 {normalized_ratio}% 流量灰度。"
        )
    elif primary_delta is not None and primary_delta <= -0.01:
        recommendation = "暂不建议切换"
        summary = f"候选模型相对基线 {primary_metric_label} 下降 {primary_delta:+.4f}，不建议直接切换默认模型。"
    else:
        recommendation = "建议小流量试验"
        summary = f"候选模型与基线模型差异有限，建议在 {_ab_scope_text(site_name, camera_name)} 使用 {normalized_ratio}% 流量并行观察。"

    suggestions = [
        f"试验范围：{_ab_scope_text(site_name, camera_name)}，建议候选模型流量占比 {normalized_ratio}%。",
        f"目标数据集：{resolved_dataset or '未指定'}，任务类型：{resolved_task or '未指定'}。",
        f"基线验证 {_validation_count(baseline_record)} 次，候选验证 {_validation_count(candidate_record)} 次。",
    ]
    if candidate_primary_metric < 0:
        suggestions.append(
            "候选模型暂时没有验证指标，建议先到模型验证页完成一次验证再决定是否灰度。"
        )
    elif primary_delta is not None and primary_delta > 0:
        suggestions.append(
            f"候选模型离线主指标 {primary_metric_label} 更优，建议重点观察现场告警量、FPS 和误报率。"
        )
    else:
        suggestions.append(
            "如果现场稳定性比离线指标更重要，建议优先选择低风险站点做试验。"
        )

    experiment_id = f"model_ab_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(candidate_record.relative_path + baseline_record.relative_path)[:6]}"
    report_dir = _hub._ops_center_dir(root) / "model_ab_experiments"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{experiment_id}.md"
    json_path = report_dir / f"{experiment_id}.json"
    record = ModelABExperimentRecord(
        experiment_id=experiment_id,
        created_at=_hub._now_text(),
        baseline_model_path=baseline_record.relative_path,
        baseline_model_name=baseline_record.name,
        candidate_model_path=candidate_record.relative_path,
        candidate_model_name=candidate_record.name,
        site_name=str(site_name or "").strip(),
        camera_name=str(camera_name or "").strip(),
        traffic_ratio=normalized_ratio,
        task_type=resolved_task,
        dataset_path=resolved_dataset,
        primary_metric_label=primary_metric_label,
        baseline_primary_metric=baseline_primary_metric,
        candidate_primary_metric=candidate_primary_metric,
        baseline_map50=baseline_map50,
        candidate_map50=candidate_map50,
        baseline_precision=baseline_precision,
        candidate_precision=candidate_precision,
        baseline_recall=baseline_recall,
        candidate_recall=candidate_recall,
        baseline_validation_count=_validation_count(baseline_record),
        candidate_validation_count=_validation_count(candidate_record),
        recommendation=recommendation,
        summary=summary,
        suggestions=suggestions,
        report_path=str(report_path),
        json_path=str(json_path),
    )
    report_lines = [
        "# 模型 A/B 灰度实验方案",
        "",
        f"- 创建时间：{record.created_at}",
        f"- 基线模型：{record.baseline_model_name}",
        f"- 候选模型：{record.candidate_model_name}",
        f"- 试验范围：{_ab_scope_text(record.site_name, record.camera_name)}",
        f"- 候选流量：{record.traffic_ratio}%",
        f"- 推荐结论：{record.recommendation}",
        "",
        "## 离线指标",
        f"- 基线 {_format_primary_metric(record.primary_metric_label, record.baseline_primary_metric)}",
        f"- 候选 {_format_primary_metric(record.primary_metric_label, record.candidate_primary_metric)}",
    ]
    if record.baseline_precision >= 0 or record.candidate_precision >= 0:
        report_lines.extend(
            [
                f"- 基线 Precision：{record.baseline_precision:.4f}"
                if record.baseline_precision >= 0
                else "- 基线 Precision：暂无",
                f"- 候选 Precision：{record.candidate_precision:.4f}"
                if record.candidate_precision >= 0
                else "- 候选 Precision：暂无",
            ]
        )
    if record.baseline_recall >= 0 or record.candidate_recall >= 0:
        report_lines.extend(
            [
                f"- 基线 Recall：{record.baseline_recall:.4f}"
                if record.baseline_recall >= 0
                else "- 基线 Recall：暂无",
                f"- 候选 Recall：{record.candidate_recall:.4f}"
                if record.candidate_recall >= 0
                else "- 候选 Recall：暂无",
            ]
        )
    report_lines.extend(["", "## 建议", *[f"- {item}" for item in record.suggestions]])
    report_path.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
    _hub._write_json(json_path, asdict(record))
    _persist_ab_record(record, project_root=root)
    return record


__all__ = ["_create_model_ab_experiment_legacy", "create_model_ab_experiment"]
