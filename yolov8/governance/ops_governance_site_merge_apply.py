from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.governance.ops_governance_site_merge_store import _policy_to_row, _rule_to_row
import yolov8.utils.ops_feature_hub as _hub


def _facade():
    from yolov8.utils import ops_governance_site_merge as facade

    return facade

def _write_partial_merge_record(
    *,
    root: Path,
    target_site,
    target_root: Path,
    default_model_path: str,
    applied_camera_rows: list[dict[str, Any]],
    applied_rule_rows: list[dict[str, Any]],
    sync_default_model: bool,
    sync_camera_policies: bool,
    sync_alert_rules: bool,
    note: str,
) -> _hub.MultiSiteSyncRecord:
    source_site_id, source_site_name = _hub._resolve_local_site_identity(root)
    created_at = _hub._now_text()
    sync_id = (
        f"sync_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
        f"{_hub._sha1_text(str(target_site.site_id) + str(target_root))[:6]}"
    )
    report_dir = _hub._ops_center_dir(root) / "multi_site_sync_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{sync_id}.md"
    checksum_payload = {
        "default_model": default_model_path if sync_default_model else "",
        "camera_policies": applied_camera_rows if sync_camera_policies else [],
        "alert_rules": applied_rule_rows if sync_alert_rules else [],
    }
    checksum_sha256 = hashlib.sha256(
        json.dumps(checksum_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    report_lines = [
        "# 多站点模型/配置同步报告",
        "",
        f"- 同步时间：{created_at}",
        f"- 源站点：{source_site_name} ({root})",
        f"- 目标站点：{target_site.site_name} ({target_root})",
        f"- 默认模型同步：{'是' if sync_default_model else '否'}",
        f"- 摄像头策略同步：{'是' if sync_camera_policies else '否'}",
        f"- 告警规则同步：{'是' if sync_alert_rules else '否'}",
        f"- 默认模型：{default_model_path or '-'}",
        f"- 摄像头策略条数：{len(applied_camera_rows)}",
        f"- 告警规则条数：{len(applied_rule_rows)}",
        f"- 校验值：{checksum_sha256}",
        "",
        "## 备注",
        f"- {note or '通过三方对比执行细粒度合并。'}",
    ]
    report_path.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
    record = _hub.MultiSiteSyncRecord(
        sync_id=sync_id,
        created_at=created_at,
        source_site_id=source_site_id,
        source_site_name=source_site_name,
        source_project_root=str(root),
        target_site_id=str(target_site.site_id or ""),
        target_site_name=str(target_site.site_name or target_site.site_id or ""),
        target_project_root=str(target_root),
        default_model_path=default_model_path,
        synced_default_model=bool(sync_default_model),
        synced_camera_policies=bool(sync_camera_policies),
        synced_alert_rules=bool(sync_alert_rules),
        camera_policy_count=len(applied_camera_rows),
        alert_rule_count=len(applied_rule_rows),
        checksum_sha256=checksum_sha256,
        status="已完成",
        note=note or "通过站点三方对比执行细粒度合并。",
        report_path=str(report_path),
    )
    rows = _hub._read_list_payload(_hub._multi_site_sync_path(root), "records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._multi_site_sync_path(root), "records", rows[:500])
    return record

def apply_multi_site_three_way_merge(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    merge_default_model: bool | None = None,
    selected_camera_ids: list[str] | tuple[str, ...] | None = None,
    selected_rule_ids: list[str] | tuple[str, ...] | None = None,
) -> list[_hub.MultiSiteSyncRecord]:
    root = _hub._get_project_root(project_root)
    diffs = _facade().build_multi_site_three_way_diff(project_root=root, template_id=template_id, target_site_ids=target_site_ids)
    if not diffs:
        return []
    site_map = {str(item.site_id or ""): item for item in _facade().list_multi_site_registry_sites(project_root=root)}
    pending_model_path, pending_training_model_path = _facade()._read_site_default_models(root)
    pending_camera_rows = [_policy_to_row(item) for item in _facade().list_camera_inference_policies(project_root=root)]
    pending_rule_rows = [_rule_to_row(item) for item in _facade()._read_alert_rules_for_site(root)]
    selected_camera_set = {str(item).strip() for item in (selected_camera_ids or []) if str(item).strip()}
    selected_rule_set = {str(item).strip() for item in (selected_rule_ids or []) if str(item).strip()}

    if not selected_camera_set and not selected_rule_set and merge_default_model is None:
        recommended = all(
            not diff.conflict_items for diff in diffs
        )
        if recommended:
            return _facade().sync_multi_site_configuration(
                project_root=root,
                target_site_ids=[item.target_site_id for item in diffs],
                sync_default_model=any("default_model" in item.recommended_components for item in diffs),
                sync_camera_policies=any("camera_policies" in item.recommended_components for item in diffs),
                sync_alert_rules=any("alert_rules" in item.recommended_components for item in diffs),
                note="通过站点配置三方对比执行推荐合并。",
            )

    records: list[_hub.MultiSiteSyncRecord] = []
    for diff in diffs:
        site = site_map.get(str(diff.target_site_id or ""))
        if site is None:
            continue
        target_root = Path(site.project_root).resolve()
        current_model_path, current_training_model_path = _facade()._read_site_default_models(target_root)
        current_camera_rows = [_policy_to_row(item) for item in _facade().list_camera_inference_policies(project_root=target_root)]
        current_rule_rows = [_rule_to_row(item) for item in _facade()._read_alert_rules_for_site(target_root)]

        sync_default = bool(merge_default_model) if merge_default_model is not None else "default_model" in diff.recommended_components
        sync_camera = bool(selected_camera_set) or ("camera_policies" in diff.recommended_components)
        sync_rules = bool(selected_rule_set) or ("alert_rules" in diff.recommended_components)

        if sync_default and pending_model_path:
            _facade()._write_site_default_models(target_root, pending_model_path, pending_training_model_path or pending_model_path)
            current_model_path = pending_model_path
            current_training_model_path = pending_training_model_path or pending_model_path

        if sync_camera:
            if selected_camera_set:
                target_map = {str(item.get("camera_id", "") or ""): dict(item) for item in current_camera_rows}
                pending_map = {str(item.get("camera_id", "") or ""): dict(item) for item in pending_camera_rows}
                for camera_id in selected_camera_set:
                    if camera_id in pending_map:
                        target_map[camera_id] = dict(pending_map[camera_id])
                    else:
                        target_map.pop(camera_id, None)
                current_camera_rows = list(target_map.values())
            else:
                current_camera_rows = list(pending_camera_rows)
            _facade()._write_list_payload(_hub._camera_policy_path(target_root), "policies", current_camera_rows)

        if sync_rules:
            if selected_rule_set:
                target_map = {str(item.get("rule_id", "") or ""): dict(item) for item in current_rule_rows}
                pending_map = {str(item.get("rule_id", "") or ""): dict(item) for item in pending_rule_rows}
                for rule_id in selected_rule_set:
                    if rule_id in pending_map:
                        target_map[rule_id] = dict(pending_map[rule_id])
                    else:
                        target_map.pop(rule_id, None)
                current_rule_rows = list(target_map.values())
            else:
                current_rule_rows = list(pending_rule_rows)
            raw_rules = [dict(item.get("raw", {}) or {}) for item in current_rule_rows]
            _facade()._write_alert_rules_for_site(target_root, raw_rules)

        record = _write_partial_merge_record(
            root=root,
            target_site=site,
            target_root=target_root,
            default_model_path=current_model_path,
            applied_camera_rows=current_camera_rows if sync_camera else [],
            applied_rule_rows=current_rule_rows if sync_rules else [],
            sync_default_model=sync_default,
            sync_camera_policies=sync_camera,
            sync_alert_rules=sync_rules,
            note=(
                "通过站点三方对比执行细粒度合并："
                f"默认模型{'是' if sync_default else '否'} / "
                f"摄像头策略{'是' if sync_camera else '否'} / "
                f"告警规则{'是' if sync_rules else '否'}。"
            ),
        )
        records.append(record)
    return records

__all__ = ["apply_multi_site_three_way_merge"]
