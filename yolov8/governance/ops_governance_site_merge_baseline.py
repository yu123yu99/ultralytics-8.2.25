from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from yolov8.governance.ops_governance_site_merge_records import OpsSiteBaselineTemplateRecord
from yolov8.governance.ops_governance_site_merge_store import (
    _baseline_index_path,
    _coerce_baseline,
    _load_baseline_rows,
    _policy_to_row,
    _rule_to_row,
)
import yolov8.utils.ops_feature_hub as _hub


def _facade():
    from yolov8.utils import ops_governance_site_merge as facade

    return facade

def save_multi_site_baseline_template(
    *,
    project_root: str | Path | None = None,
    name: str = "",
    site_group: str = "",
    note: str = "",
    template_id: str = "",
) -> OpsSiteBaselineTemplateRecord:
    root = _hub._get_project_root(project_root)
    default_model_path, training_model_path = _facade()._read_site_default_models(root)
    camera_rows = [_policy_to_row(item) for item in _facade().list_camera_inference_policies(project_root=root)]
    alert_rows = [_rule_to_row(item) for item in _facade()._read_alert_rules_for_site(root)]
    current_time = _hub._now_text()
    normalized_name = str(name or "").strip() or "当前站点基线"
    normalized_id = str(template_id or "").strip() or f"site_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(normalized_name)[:6]}"
    report_dir = _hub._ops_center_dir(root) / "multi_site_baselines"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{normalized_id}.md"
    json_path = report_dir / f"{normalized_id}.json"
    record = OpsSiteBaselineTemplateRecord(
        template_id=normalized_id,
        name=normalized_name,
        created_at=current_time,
        updated_at=current_time,
        source_project_root=str(root),
        site_group=str(site_group or "").strip(),
        note=str(note or "").strip(),
        default_model_path=default_model_path,
        training_model_path=training_model_path,
        camera_policy_count=len(camera_rows),
        alert_rule_count=len(alert_rows),
        camera_policy_rows=camera_rows,
        alert_rule_rows=alert_rows,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    markdown_lines = [
        "# 站点配置基线模板",
        "",
        f"- 模板名称：{record.name}",
        f"- 创建时间：{record.created_at}",
        f"- 源项目：{record.source_project_root}",
        f"- 默认模型：{record.default_model_path or '未配置'}",
        f"- 训练模型：{record.training_model_path or '未配置'}",
        f"- 摄像头策略数量：{record.camera_policy_count}",
        f"- 告警规则数量：{record.alert_rule_count}",
        f"- 站点组：{record.site_group or '未指定'}",
        f"- 备注：{record.note or '无'}",
    ]
    markdown_path.write_text("\n".join(markdown_lines).rstrip() + "\n", encoding="utf-8")
    _hub._write_json(json_path, asdict(record))
    rows = [row for row in _load_baseline_rows(root) if str(row.get("template_id", "") or "") != record.template_id]
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_baseline_index_path(root), "multi_site_baseline_templates", rows[:100])
    return record

def list_multi_site_baseline_templates(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsSiteBaselineTemplateRecord]:
    rows = _load_baseline_rows(project_root)
    records = [item for item in (_coerce_baseline(row) for row in rows) if item is not None]
    records = sorted(records, key=lambda item: item.updated_at or item.created_at, reverse=True)
    return records[:limit] if limit else records

def _resolve_baseline_template(project_root: str | Path | None = None, template_id: str = "") -> OpsSiteBaselineTemplateRecord:
    templates = list_multi_site_baseline_templates(project_root=project_root)
    if template_id:
        for template in templates:
            if str(template.template_id) == str(template_id):
                return template
    if templates:
        return templates[0]
    return save_multi_site_baseline_template(project_root=project_root, name="当前站点基线")

__all__ = [
    "save_multi_site_baseline_template",
    "list_multi_site_baseline_templates",
    "_resolve_baseline_template",
]
