"""Model release risk assessment helpers."""

from __future__ import annotations

import logging

from yolov8.utils.ops_acceptance_gate_common import (
    DatasetQualityRecord,
    ModelReleaseRiskAssessment,
    Path,
    ValidationReportRecord,
    _get_project_root,
    _list_records_from_index,
    _model_release_risk_path,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _read_list_payload,
    _same_dataset,
    _sha1_text,
    _to_float,
    _write_list_payload,
    asdict,
    datetime,
    json,
    list_alert_tickets,
    list_dataset_quality_rankings,
    list_model_release_records,
    list_resource_queue_items,
    list_site_backup_records,
    list_stability_inspections,
    list_validation_report_records,
)


logger = logging.getLogger(__name__)

__all__ = [
    '_split_alert_categories',
    '_risk_level',
    'list_model_release_risk_assessments',
    '_find_validation_map50_for_model',
    '_find_dataset_score',
    'assess_model_release_risk',
]

def _split_alert_categories(category_text: str) -> list[str]:
    text = str(category_text or "").strip()
    if not text:
        return ["未分类"]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()] or ["未分类"]
    except json.JSONDecodeError as exc:
        logger.debug("Alert categories are not JSON; using delimiter parsing: %s", exc)
    separators = [",", "，", ";", "；", "|", "/"]
    values = [text]
    for sep in separators:
        if sep in text:
            values = [part.strip() for part in text.split(sep)]
            break
    return [item for item in values if item] or ["未分类"]

def _risk_level(score: float) -> str:
    if score >= 70:
        return "高"
    if score >= 40:
        return "中"
    return "低"

def list_model_release_risk_assessments(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[ModelReleaseRiskAssessment]:
    """读取模型发布风险评分历史。"""

    records = _list_records_from_index(_model_release_risk_path(project_root), "assessments", ModelReleaseRiskAssessment)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records

def _find_validation_map50_for_model(model_path: str, records: list[ValidationReportRecord]) -> float:
    model_name = Path(model_path).name.lower()
    for record in records:
        if model_name and Path(record.model_path).name.lower() == model_name:
            return _to_float(record.metrics.get("mAP50", record.metrics.get("map50", 0.0)))
    if records:
        return _to_float(records[0].metrics.get("mAP50", records[0].metrics.get("map50", 0.0)))
    return 0.0

def _find_dataset_score(dataset_path: str, records: list[DatasetQualityRecord]) -> float:
    if dataset_path:
        for record in records:
            if _same_dataset(record.image_dir, dataset_path) or _same_dataset(Path(record.image_dir).parent, dataset_path):
                return record.score
    return records[0].score if records else 0.0

def assess_model_release_risk(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    model_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
) -> ModelReleaseRiskAssessment:
    """结合验证、数据质量、工单、资源和备份状态给模型发布打风险分。"""

    root = _get_project_root(project_root)
    releases = list_model_release_records(project_root=root)
    release = next((item for item in releases if item.release_id == release_id), None) if release_id else (releases[0] if releases else None)
    selected_model = _normalize_path_text(model_path) or (release.model_path if release else "")
    selected_dataset = _normalize_path_text(dataset_path) or (release.dataset_path if release else "")
    validation_records = list_validation_report_records(project_root=root, limit=50)
    quality_records = list_dataset_quality_rankings(project_root=root)
    tickets = list_alert_tickets(project_root=root)
    open_tickets = [item for item in tickets if item.status in ("待处理", "处理中")]
    backups = list_site_backup_records(project_root=root)
    stability = list_stability_inspections(project_root=root)
    queue_waiting = len(list_resource_queue_items(project_root=root, status="等待资源"))
    validation_map50 = _find_validation_map50_for_model(selected_model, validation_records)
    dataset_score = _find_dataset_score(selected_dataset, quality_records)

    score = 0.0
    reasons: list[str] = []
    suggestions: list[str] = []
    if not selected_model:
        score += 25
        reasons.append("未指定待发布模型。")
        suggestions.append("请先从模型库选择要发布的模型，再执行发布风险评分。")
    if not validation_records:
        score += 25
        reasons.append("暂无模型验证报告。")
        suggestions.append("发布前建议至少完成一次当前数据集验证，并写入验证报告中心。")
    elif validation_map50 <= 0:
        score += 18
        reasons.append("未找到该模型的有效 mAP50 指标。")
        suggestions.append("请使用目标数据集补跑验证，确认 mAP、Precision、Recall 后再发布。")
    elif validation_map50 < 0.50:
        score += 25
        reasons.append(f"模型 mAP50={validation_map50:.4f}，低于生产发布建议阈值。")
        suggestions.append("建议暂缓发布，优先补充数据或回到上一个稳定模型。")
    elif validation_map50 < 0.75:
        score += 12
        reasons.append(f"模型 mAP50={validation_map50:.4f}，仍需谨慎灰度。")
        suggestions.append("建议只在低风险摄像头小流量灰度，并启用上线观察窗口。")

    if not quality_records:
        score += 15
        reasons.append("暂无数据集质量评分。")
        suggestions.append("发布前建议先在数据集页面生成质量排行榜和修复建议。")
    elif dataset_score < 70:
        score += 18
        reasons.append(f"关联数据集质量评分 {dataset_score:.1f}，存在明显质量风险。")
        suggestions.append("建议先处理坏图、空标签、越界标签和长尾类别后再发布。")
    elif dataset_score < 85:
        score += 8
        reasons.append(f"关联数据集质量评分 {dataset_score:.1f}，建议继续补强。")

    if open_tickets:
        added = min(len(open_tickets) * 5, 20)
        score += added
        reasons.append(f"当前仍有 {len(open_tickets)} 个未闭环工单。")
        suggestions.append("建议先完成高优先级告警处置，再扩大模型发布范围。")
    latest_stability = stability[0] if stability else None
    if latest_stability and latest_stability.error_count:
        score += 15
        reasons.append("最近稳定性巡检存在风险项。")
        suggestions.append("建议先处理运行守护风险，避免把环境问题误判为模型问题。")
    elif not latest_stability:
        score += 8
        reasons.append("暂无稳定性巡检记录。")
        suggestions.append("发布前建议执行一次稳定性巡检并留档。")
    if not backups:
        score += 10
        reasons.append("尚未检测到站点级备份。")
        suggestions.append("发布前建议创建站点级备份，确保可一键回滚/恢复。")
    if queue_waiting:
        score += min(queue_waiting * 5, 10)
        reasons.append(f"资源队列仍有 {queue_waiting} 个等待任务。")
        suggestions.append("建议待训练/验证资源恢复后再执行发布动作。")
    if release and release.rolled_back:
        score += 12
        reasons.append("所选发布记录已发生回滚。")
        suggestions.append("请复盘回滚原因，确认修复后再重新发布。")

    score = min(round(score, 1), 100.0)
    level = _risk_level(score)
    if not reasons:
        reasons.append("当前未发现明显发布风险。")
        suggestions.append("可以执行小流量灰度，并继续保留 24 小时观察窗口。")

    generated_at = _now_text()
    assessment_id = f"release_risk_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_sha1_text(selected_model or 'model')[:6]}"
    report_dir = _ops_center_dir(root) / "model_release_risk"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{assessment_id}.md"
    lines = [
        "# 模型发布风险评分报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 风险等级：{level}",
        f"- 风险分：{score:.1f}",
        f"- 模型：{selected_model or '-'}",
        f"- 发布记录：{release.release_id if release else '-'}",
        f"- 数据集：{selected_dataset or '-'}",
        f"- mAP50：{validation_map50:.4f}",
        f"- 数据集质量评分：{dataset_score:.1f}",
        f"- 未闭环工单：{len(open_tickets)}",
        "",
        "## 风险原因",
        *[f"- {item}" for item in reasons],
        "",
        "## 发布建议",
        *[f"- {item}" for item in suggestions],
    ]
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = ModelReleaseRiskAssessment(
        assessment_id=assessment_id,
        generated_at=generated_at,
        model_path=selected_model,
        release_id=release.release_id if release else "",
        dataset_path=selected_dataset,
        risk_score=score,
        risk_level=level,
        validation_map50=validation_map50,
        dataset_score=dataset_score,
        open_ticket_total=len(open_tickets),
        resource_queue_waiting=queue_waiting,
        reasons=reasons,
        suggestions=suggestions,
        report_path=str(report_path),
    )
    rows = _read_list_payload(_model_release_risk_path(root), "assessments")
    rows.insert(0, asdict(record))
    _write_list_payload(_model_release_risk_path(root), "assessments", rows[:300])
    return record
