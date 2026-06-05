from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.governance.ops_governance_site_merge_baseline import _resolve_baseline_template
from yolov8.governance.ops_governance_site_merge_records import OpsSiteThreeWayDiffRecord
from yolov8.governance.ops_governance_site_merge_store import (
    _baseline_index_path,
    _build_item_diff_rows,
    _coerce_three_way,
    _compare_component,
    _load_three_way_rows,
    _policy_summary,
    _policy_to_row,
    _rule_summary,
    _rule_to_row,
)
import yolov8.utils.ops_feature_hub as _hub


def _facade():
    from yolov8.utils import ops_governance_site_merge as facade

    return facade

def build_multi_site_three_way_diff(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
) -> list[OpsSiteThreeWayDiffRecord]:
    root = _hub._get_project_root(project_root)
    baseline = _resolve_baseline_template(root, template_id=template_id)
    pending_model_path, pending_training_model_path = _facade()._read_site_default_models(root)
    pending_camera_rows = [_policy_to_row(item) for item in _facade().list_camera_inference_policies(project_root=root)]
    pending_alert_rows = [_rule_to_row(item) for item in _facade()._read_alert_rules_for_site(root)]
    previews = list(_facade().build_multi_site_sync_previews(project_root=root, target_site_ids=target_site_ids))
    target_map = {
        str(item.site_id or ""): item
        for item in _facade().list_multi_site_registry_sites(project_root=root)
    }
    report_dir = _hub._ops_center_dir(root) / "multi_site_three_way_diff"
    report_dir.mkdir(parents=True, exist_ok=True)

    records: list[OpsSiteThreeWayDiffRecord] = []
    rows = _load_three_way_rows(root)
    for preview in previews:
        target_site = target_map.get(str(getattr(preview, "site_id", "") or ""))
        site_root_text = str(getattr(preview, "project_root", "") or getattr(target_site, "project_root", "") or "")
        site_root = Path(site_root_text).resolve() if site_root_text else Path(root)
        current_training_model = ""
        current_camera_rows: list[dict[str, Any]] = []
        current_alert_rows: list[dict[str, Any]] = []
        if site_root.exists():
            _, current_training_model = _facade()._read_site_default_models(site_root)
            current_camera_rows = [_policy_to_row(item) for item in _facade().list_camera_inference_policies(project_root=site_root)]
            current_alert_rows = [_rule_to_row(item) for item in _facade()._read_alert_rules_for_site(site_root)]

        current_vs_baseline = "；".join(
            [
                _compare_component("默认模型", preview.target_model_path, baseline.default_model_path),
                _compare_component("摄像头策略数量", len(current_camera_rows), baseline.camera_policy_count),
                _compare_component("告警规则数量", len(current_alert_rows), baseline.alert_rule_count),
            ]
        )
        pending_vs_baseline = "；".join(
            [
                _compare_component("默认模型", pending_model_path, baseline.default_model_path),
                _compare_component("摄像头策略数量", len(pending_camera_rows), baseline.camera_policy_count),
                _compare_component("告警规则数量", len(pending_alert_rows), baseline.alert_rule_count),
            ]
        )
        pending_vs_current = "；".join(
            [
                _compare_component("默认模型", pending_model_path, preview.target_model_path),
                _compare_component("摄像头策略数量", len(pending_camera_rows), len(current_camera_rows)),
                _compare_component("告警规则数量", len(pending_alert_rows), len(current_alert_rows)),
            ]
        )

        camera_diffs, camera_conflicts = _build_item_diff_rows(
            baseline_rows=list(baseline.camera_policy_rows or []),
            current_rows=current_camera_rows,
            pending_rows=pending_camera_rows,
            item_id_key="camera_id",
            item_type="camera_policy",
            label_builder=lambda item_id, baseline_row, current_row, pending_row: (
                str((pending_row or current_row or baseline_row or {}).get("camera_label", "") or item_id)
            ),
            summary_builder=_policy_summary,
        )
        rule_diffs, rule_conflicts = _build_item_diff_rows(
            baseline_rows=list(baseline.alert_rule_rows or []),
            current_rows=current_alert_rows,
            pending_rows=pending_alert_rows,
            item_id_key="rule_id",
            item_type="alert_rule",
            label_builder=lambda item_id, baseline_row, current_row, pending_row: (
                str((pending_row or current_row or baseline_row or {}).get("name", "") or item_id)
            ),
            summary_builder=_rule_summary,
        )

        recommended_components: list[str] = []
        if preview.model_diff:
            recommended_components.append("default_model")
        if any(bool(item.get("recommended", False)) for item in camera_diffs):
            recommended_components.append("camera_policies")
        if any(bool(item.get("recommended", False)) for item in rule_diffs):
            recommended_components.append("alert_rules")

        conflict_items = [*camera_conflicts, *rule_conflicts]
        if not recommended_components:
            merge_suggestion = "当前站点与待发布版本已经基本一致，可暂不执行合并。"
        elif conflict_items:
            merge_suggestion = f"存在 {len(conflict_items)} 项冲突，建议先预览冲突项，再按安全项逐项合并。"
        else:
            merge_suggestion = "当前站点、基线模板与待发布版本存在差异，建议优先按推荐项执行细粒度合并。"

        diff_id = f"three_way_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(preview.site_id + baseline.template_id)[:6]}"
        markdown_path = report_dir / f"{diff_id}.md"
        json_path = report_dir / f"{diff_id}.json"
        record = OpsSiteThreeWayDiffRecord(
            diff_id=diff_id,
            generated_at=_hub._now_text(),
            template_id=baseline.template_id,
            template_name=baseline.name,
            target_site_id=preview.site_id,
            target_site_name=preview.site_name,
            target_group_name="",
            current_vs_baseline_summary=current_vs_baseline,
            pending_vs_baseline_summary=pending_vs_baseline,
            pending_vs_current_summary=pending_vs_current,
            merge_suggestion=merge_suggestion,
            recommended_components=recommended_components,
            camera_policy_diffs=camera_diffs,
            alert_rule_diffs=rule_diffs,
            conflict_items=conflict_items,
            markdown_path=str(markdown_path),
            json_path=str(json_path),
        )
        markdown_lines = [
            "# 站点配置三方对比与合并建议",
            "",
            f"- 生成时间：{record.generated_at}",
            f"- 目标站点：{record.target_site_name}",
            f"- 基线模板：{record.template_name}",
            f"- 当前站点 vs 基线：{record.current_vs_baseline_summary}",
            f"- 待发布版本 vs 基线：{record.pending_vs_baseline_summary}",
            f"- 待发布版本 vs 当前站点：{record.pending_vs_current_summary}",
            f"- 合并建议：{record.merge_suggestion}",
            f"- 推荐组件：{'、'.join(record.recommended_components) if record.recommended_components else '无需合并'}",
            f"- 冲突项：{'、'.join(record.conflict_items) if record.conflict_items else '无'}",
        ]
        markdown_path.write_text("\n".join(markdown_lines).rstrip() + "\n", encoding="utf-8")
        _hub._write_json(json_path, asdict(record))
        rows.insert(0, asdict(record))
        records.append(record)

    if records:
        _hub._write_list_payload(_baseline_index_path(root), "multi_site_three_way_diffs", rows[:200])
    return records

def list_multi_site_three_way_diffs(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    limit: int | None = None,
) -> list[OpsSiteThreeWayDiffRecord]:
    rows = _load_three_way_rows(project_root)
    records = [item for item in (_coerce_three_way(row) for row in rows) if item is not None]
    if site_id:
        records = [item for item in records if str(item.target_site_id or "") == str(site_id or "")]
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records

__all__ = ["build_multi_site_three_way_diff", "list_multi_site_three_way_diffs"]
