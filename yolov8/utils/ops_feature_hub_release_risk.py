"""Model release risk assessment facade logic."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from yolov8.utils import ops_feature_hub_compat as _ops_feature_hub_compat
from yolov8.utils.ops_feature_hub_compat_core import _get_project_root, _normalize_path_text, _now_text
from yolov8.utils.ops_feature_hub_extra_records import ModelReleaseRiskAssessment
from yolov8.utils.ops_validation_reports import list_validation_report_records

__all__ = ["assess_model_release_risk"]


def _feature_hub():
    return import_module("yolov8.utils.ops_feature_hub")

def assess_model_release_risk(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    model_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
) -> ModelReleaseRiskAssessment:
    root = _get_project_root(project_root)
    legacy_record = _ops_feature_hub_compat.assess_model_release_risk(
        project_root=root,
        release_id=release_id,
        model_path=model_path,
        dataset_path=dataset_path,
    )

    hub = _feature_hub()
    releases = hub.list_model_release_records(project_root=root)
    release = next((item for item in releases if item.release_id == release_id), None) if release_id else (releases[0] if releases else None)
    selected_model = _normalize_path_text(model_path) or (release.model_path if release else getattr(legacy_record, 'model_path', ''))
    selected_dataset = _normalize_path_text(dataset_path) or (release.dataset_path if release else getattr(legacy_record, 'dataset_path', ''))
    validation_records = list_validation_report_records(project_root=root, limit=50)
    matching_record = None
    for item in validation_records:
        if selected_model and _normalize_path_text(getattr(item, 'model_path', '')) != _normalize_path_text(selected_model):
            continue
        if selected_dataset and _normalize_path_text(getattr(item, 'dataset_path', '')) != _normalize_path_text(selected_dataset):
            continue
        matching_record = item
        break
    if matching_record is None and validation_records:
        matching_record = validation_records[0]

    metrics = dict(getattr(matching_record, 'metrics', {}) or {})
    task_type = str(metrics.get('task_type') or 'detect')
    primary_label = str(metrics.get('primary_metric_label') or ('Top1' if task_type == 'classify' else 'mAP50'))
    primary_value_raw = metrics.get(primary_label)
    if primary_value_raw is None and primary_label == 'Top1':
        primary_value_raw = metrics.get('Accuracy', 0.0)
    try:
        primary_value = float(primary_value_raw or 0.0)
    except (TypeError, ValueError):
        primary_value = 0.0

    report_path = Path(str(getattr(legacy_record, 'report_path', '') or ''))
    if report_path.is_file():
        lines = [
            '# \u6a21\u578b\u53d1\u5e03\u98ce\u9669\u8bc4\u4f30\u62a5\u544a',
            '',
            f'- \u751f\u6210\u65f6\u95f4\uff1a{getattr(legacy_record, "generated_at", "") or _now_text()}',
            f'- 风险等级：{str(getattr(legacy_record, "risk_level", "") or "?")}',
            f'- \u98ce\u9669\u5206\uff1a{float(getattr(legacy_record, "risk_score", 0.0) or 0.0):.1f}',
            f'- \u6a21\u578b\uff1a{selected_model or "-"}',
            f'- \u53d1\u5e03\u8bb0\u5f55\uff1a{release.release_id if release else getattr(legacy_record, "release_id", "-") or "-"}',
            f'- \u6570\u636e\u96c6\uff1a{selected_dataset or "-"}',
            f'- {primary_label}：{primary_value:.4f}',
            f'- \u6570\u636e\u96c6\u8d28\u91cf\u8bc4\u5206\uff1a{float(getattr(legacy_record, "dataset_score", 0.0) or 0.0):.1f}',
            f'- \u672a\u95ed\u73af\u5de5\u5355\uff1a{int(getattr(legacy_record, "open_ticket_total", 0) or 0)}',
            '',
            '## \u98ce\u9669\u539f\u56e0',
            *[f'- {item}' for item in list(getattr(legacy_record, 'reasons', []) or [])],
            '',
            '## 处理建议',
            *[f'- {item}' for item in list(getattr(legacy_record, 'suggestions', []) or [])],
        ]
        report_path.write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')

    return ModelReleaseRiskAssessment(
        assessment_id=str(getattr(legacy_record, 'assessment_id', '')),
        generated_at=str(getattr(legacy_record, 'generated_at', '') or _now_text()),
        model_path=selected_model,
        release_id=str(getattr(legacy_record, 'release_id', '') or (release.release_id if release else '')),
        dataset_path=selected_dataset,
        risk_score=float(getattr(legacy_record, 'risk_score', 0.0) or 0.0),
        risk_level=str(getattr(legacy_record, 'risk_level', '?') or '?'),
        validation_map50=float(getattr(legacy_record, 'validation_map50', 0.0) or 0.0),
        dataset_score=float(getattr(legacy_record, 'dataset_score', 0.0) or 0.0),
        open_ticket_total=int(getattr(legacy_record, 'open_ticket_total', 0) or 0),
        resource_queue_waiting=int(getattr(legacy_record, 'resource_queue_waiting', 0) or 0),
        task_type=task_type,
        validation_primary_metric_label=primary_label,
        validation_primary_metric_value=primary_value,
        assessed_at=str(getattr(legacy_record, 'generated_at', '') or _now_text()),
        summary=str(getattr(legacy_record, 'summary', '') or ''),
        reasons=list(getattr(legacy_record, 'reasons', []) or []),
        suggestions=list(getattr(legacy_record, 'suggestions', []) or []),
        report_path=str(report_path),
        json_path=str(getattr(legacy_record, 'json_path', '') or ''),
    )
