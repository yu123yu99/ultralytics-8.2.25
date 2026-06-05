from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from yolov8.governance.ops_governance_site_merge_records import (
    OpsSiteBaselineTemplateRecord,
    OpsSiteThreeWayDiffRecord,
)
from yolov8.utils.ops_feature_hub_compat_common import _to_bool, _to_float
import yolov8.utils.ops_feature_hub as _hub

def _baseline_index_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_governance_path(project_root)

def _load_baseline_rows(project_root: str | Path | None = None) -> list[dict]:
    return [dict(item) for item in _hub._read_list_payload(_baseline_index_path(project_root), "multi_site_baseline_templates") if isinstance(item, dict)]

def _load_three_way_rows(project_root: str | Path | None = None) -> list[dict]:
    return [dict(item) for item in _hub._read_list_payload(_baseline_index_path(project_root), "multi_site_three_way_diffs") if isinstance(item, dict)]

def _coerce_baseline(payload: dict) -> OpsSiteBaselineTemplateRecord | None:
    if not isinstance(payload, dict):
        return None
    allowed = {item.name for item in fields(OpsSiteBaselineTemplateRecord)}
    normalized = {key: value for key, value in dict(payload).items() if key in allowed}
    normalized.setdefault("camera_policy_rows", [])
    normalized.setdefault("alert_rule_rows", [])
    return OpsSiteBaselineTemplateRecord(**normalized)

def _coerce_three_way(payload: dict) -> OpsSiteThreeWayDiffRecord | None:
    if not isinstance(payload, dict):
        return None
    allowed = {item.name for item in fields(OpsSiteThreeWayDiffRecord)}
    normalized = {key: value for key, value in dict(payload).items() if key in allowed}
    normalized.setdefault("camera_policy_diffs", [])
    normalized.setdefault("alert_rule_diffs", [])
    normalized.setdefault("conflict_items", [])
    return OpsSiteThreeWayDiffRecord(**normalized)

def _policy_to_row(policy) -> dict[str, Any]:
    return {
        "camera_id": str(getattr(policy, "camera_id", "") or ""),
        "camera_label": str(getattr(policy, "camera_label", "") or getattr(policy, "camera_id", "") or ""),
        "source": str(getattr(policy, "source", "") or ""),
        "model_path": str(getattr(policy, "model_path", "") or ""),
        "confidence": _to_float(getattr(policy, "confidence", 0.25), 0.25),
        "roi": str(getattr(policy, "roi", "") or ""),
        "alert_rule": str(getattr(policy, "alert_rule", "") or ""),
        "enabled": _to_bool(getattr(policy, "enabled", True), True),
    }

def _rule_to_row(rule: dict[str, Any]) -> dict[str, Any]:
    payload = dict(rule or {})
    return {
        "rule_id": str(payload.get("id", "") or payload.get("rule_id", "") or payload.get("name", "") or ""),
        "name": str(payload.get("name", "") or payload.get("id", "") or "未命名规则"),
        "level": str(payload.get("level", "") or payload.get("severity", "") or ""),
        "category": str(payload.get("category", "") or payload.get("type", "") or ""),
        "condition": str(payload.get("condition", "") or payload.get("expr", "") or payload.get("match", "") or ""),
        "enabled": _to_bool(payload.get("enabled", True), True),
        "raw": payload,
    }

def _policy_summary(row: dict[str, Any] | None) -> str:
    if not row:
        return "无"
    return (
        f"模型:{row.get('model_path', '-') or '-'} | "
        f"置信度:{float(row.get('confidence', 0.25) or 0.25):.2f} | "
        f"规则:{row.get('alert_rule', '-') or '-'} | "
        f"状态:{'启用' if bool(row.get('enabled', True)) else '停用'}"
    )

def _rule_summary(row: dict[str, Any] | None) -> str:
    if not row:
        return "无"
    return (
        f"{row.get('name', '未命名规则')} | "
        f"级别:{row.get('level', '-') or '-'} | "
        f"类型:{row.get('category', '-') or '-'} | "
        f"状态:{'启用' if bool(row.get('enabled', True)) else '停用'}"
    )

def _compare_component(label: str, current_value, baseline_value) -> str:
    if current_value == baseline_value:
        return f"{label}一致"
    return f"{label} {current_value or '未配置'} -> {baseline_value or '未配置'}"

def _build_item_diff_rows(
    *,
    baseline_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    pending_rows: list[dict[str, Any]],
    item_id_key: str,
    item_type: str,
    label_builder,
    summary_builder,
) -> tuple[list[dict[str, Any]], list[str]]:
    baseline_map = {str(item.get(item_id_key, "") or ""): dict(item) for item in baseline_rows if str(item.get(item_id_key, "") or "").strip()}
    current_map = {str(item.get(item_id_key, "") or ""): dict(item) for item in current_rows if str(item.get(item_id_key, "") or "").strip()}
    pending_map = {str(item.get(item_id_key, "") or ""): dict(item) for item in pending_rows if str(item.get(item_id_key, "") or "").strip()}
    all_ids = sorted(set(baseline_map) | set(current_map) | set(pending_map))
    rows: list[dict[str, Any]] = []
    conflicts: list[str] = []
    for item_id in all_ids:
        baseline = baseline_map.get(item_id)
        current = current_map.get(item_id)
        pending = pending_map.get(item_id)
        baseline_sig = json.dumps(baseline or {}, ensure_ascii=False, sort_keys=True)
        current_sig = json.dumps(current or {}, ensure_ascii=False, sort_keys=True)
        pending_sig = json.dumps(pending or {}, ensure_ascii=False, sort_keys=True)
        conflict = current_sig != baseline_sig and pending_sig != baseline_sig and current_sig != pending_sig
        if conflict:
            change_type = "冲突"
        elif current_sig == pending_sig:
            change_type = "一致"
        elif baseline is None and pending is not None:
            change_type = "新增"
        elif pending is None:
            change_type = "删除"
        else:
            change_type = "变更"
        label = label_builder(item_id, baseline, current, pending)
        row = {
            "item_id": item_id,
            "item_type": item_type,
            "label": label,
            "baseline_summary": summary_builder(baseline),
            "current_summary": summary_builder(current),
            "pending_summary": summary_builder(pending),
            "change_type": change_type,
            "conflict": conflict,
            "recommended": (pending_sig != current_sig) and not conflict,
        }
        rows.append(row)
        if conflict:
            conflicts.append(label)
    return rows, conflicts

__all__ = [
    "_baseline_index_path",
    "_load_baseline_rows",
    "_load_three_way_rows",
    "_coerce_baseline",
    "_coerce_three_way",
    "_policy_to_row",
    "_rule_to_row",
    "_policy_summary",
    "_rule_summary",
    "_compare_component",
    "_build_item_diff_rows",
]
