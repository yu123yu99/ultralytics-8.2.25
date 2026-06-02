"""Shared payload coercion and small lookup helpers for the ops feature hub."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat_core import _now_text, _sha1_text, _to_bool
from yolov8.utils.ops_feature_hub_records import OpsPolicyRule

__all__ = [
    "_OPS_LEDGER_MODULE_LABELS",
    "_OPS_LEDGER_TARGET_PAGES",
    "_ops_ledger_module_label",
    "_ops_ledger_target_page",
    "_coerce_record_payload",
    "_coerce_ops_policy_rule",
    "_ops_policy_report_window",
]

_OPS_LEDGER_MODULE_LABELS = {
    "model_release_history": "模型发布记录",
    "dataset_version_snapshots": "数据集版本快照",
    "alert_ticket_center": "告警工单",
    "camera_inference_policies": "摄像头推理策略",
    "multi_site_registry": "多站点注册表",
    "multi_site_health_snapshots": "多站点健康快照",
    "ops_message_inbox": "运维消息收件箱",
    "ops_policy_orchestration": "策略编排",
    "offline_diagnostic_packages": "离线诊断包",
    "protected_diagnostic_packages": "加密诊断包",
    "ops_center_storage_tiering": "冷热分层归档",
    "field_acceptance_score_reports": "现场验收评分",
    "multi_site_effect_comparisons": "多站点效果对比",
}

_OPS_LEDGER_TARGET_PAGES = {
    "模型发布记录": "model_library",
    "数据集版本快照": "dataset",
    "告警工单": "ops_closed_loop",
    "摄像头推理策略": "multicam",
    "多站点注册表": "multi_site_registry",
    "多站点健康快照": "multi_site_health",
    "运维消息收件箱": "ops_inbox",
    "策略编排": "ops_policy_orchestration",
    "离线诊断包": "ops_closed_loop",
    "加密诊断包": "ops_closed_loop",
    "冷热分层归档": "ops_closed_loop",
    "现场验收评分": "field_acceptance_score",
    "多站点效果对比": "multi_site_effect_compare",
}

def _ops_ledger_module_label(source_file: Path, key: str = "") -> str:
    stem = source_file.stem
    if stem in _OPS_LEDGER_MODULE_LABELS:
        return _OPS_LEDGER_MODULE_LABELS[stem]
    if "validation" in stem:
        return "验证报告"
    if "diagnostic" in stem:
        return "诊断包"
    if "backup" in stem:
        return "站点备份"
    if "health" in stem:
        return "健康巡检"
    if "policy" in stem or "rule" in stem:
        return "策略编排"
    return key or stem

def _ops_ledger_target_page(module: str) -> str:
    return _OPS_LEDGER_TARGET_PAGES.get(module, "ops_governance_center")

def _coerce_record_payload(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    if hasattr(item, "__dataclass_fields__"):
        return asdict(item)
    if hasattr(item, "__dict__"):
        return dict(vars(item))
    return dict(item or {})

def _coerce_ops_policy_rule(payload: dict[str, Any] | OpsPolicyRule) -> OpsPolicyRule | None:
    if isinstance(payload, OpsPolicyRule):
        return payload
    mapping = _coerce_record_payload(payload)
    if not mapping:
        return None
    now_text = _now_text()
    return OpsPolicyRule(
        rule_id=str(mapping.get("rule_id") or f"ops_policy_{_sha1_text(str(mapping))[:8]}"),
        name=str(mapping.get("name") or "未命名策略"),
        description=str(mapping.get("description") or ""),
        enabled=_to_bool(mapping.get("enabled", True), True),
        min_signal_count=max(int(mapping.get("min_signal_count", 2) or 2), 1),
        signal_sources=[str(item) for item in list(mapping.get("signal_sources") or []) if str(item).strip()],
        min_priority=max(int(mapping.get("min_priority", 2) or 2), 1),
        health_consecutive=max(int(mapping.get("health_consecutive", 2) or 2), 1),
        batch_failed_threshold=max(int(mapping.get("batch_failed_threshold", 1) or 1), 1),
        observation_keywords=[str(item) for item in list(mapping.get("observation_keywords") or []) if str(item).strip()],
        actions=[str(item) for item in list(mapping.get("actions") or []) if str(item).strip()],
        cooldown_minutes=max(int(mapping.get("cooldown_minutes", 60) or 60), 1),
        created_at=str(mapping.get("created_at") or now_text),
        updated_at=str(mapping.get("updated_at") or now_text),
        note=str(mapping.get("note") or ""),
    )

def _ops_policy_report_window(period_type: str, anchor_time: datetime | None = None) -> tuple[str, datetime, datetime, str]:
    current = anchor_time or datetime.now()
    normalized = str(period_type or "daily").strip().lower()
    if normalized not in {"daily", "weekly"}:
        normalized = "daily"
    if normalized == "weekly":
        start = current - timedelta(days=current.weekday())
        start = start.replace(hour=0, minute=0, second=0, microsecond=0)
        end = current
        label = f"{start.strftime('%Y-%m-%d')} 至 {end.strftime('%Y-%m-%d')} 周报"
        return normalized, start, end, label
    start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    end = current
    label = f"{current.strftime('%Y-%m-%d')} 日报"
    return normalized, start, end, label
