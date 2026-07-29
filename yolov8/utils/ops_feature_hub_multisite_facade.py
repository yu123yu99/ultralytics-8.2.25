"""Multi-site facade adapters used by ops_feature_hub."""

from __future__ import annotations

from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Callable

from yolov8.utils import ops_feature_hub_compat as _ops_feature_hub_compat
from yolov8.utils.ops_feature_hub_compat_core import _get_project_root, _to_bool
from yolov8.utils.ops_feature_hub_payloads import _coerce_record_payload
from yolov8.utils.ops_feature_hub_records import (
    MultiSiteBatchQueueItem,
    MultiSiteHealthPredictionFollowupRecord,
    MultiSiteRegistrySite,
    MultiSiteSyncPreview,
    MultiSiteTopologySnapshot,
)

__all__ = [
    "_normalize_health_status_text",
    "_match_multi_site_sync_health_filter",
    "save_multi_site_registry_sites",
    "run_multi_site_health_prediction_followups",
    "process_multi_site_batch_queue",
    "build_multi_site_topology_snapshot",
]


def _feature_hub():
    return import_module("yolov8.utils.ops_feature_hub")

def _normalize_health_status_text(status: str) -> str:
    text = str(status or "").strip()
    if not text:
        return "未知"
    if "配置" in text and "修复" in text:
        return "配置待修复"
    if "高" in text or "严重" in text:
        return "高风险"
    if "中" in text or "警" in text:
        return "中风险"
    if "低" in text:
        return "低风险"
    if "停" in text or "禁" in text:
        return "停用"
    if "正常" in text or "健康" in text:
        return "正常"
    return text


def _match_multi_site_sync_health_filter(preview: MultiSiteSyncPreview, health_filter: str = "") -> bool:
    selected = str(health_filter or "全部站点").strip()
    status = _normalize_health_status_text(preview.health_status)
    if selected in {"", "全部", "全部站点"}:
        return True
    if selected == "仅健康站点":
        return preview.enabled and status in {"正常", "低风险"}
    if selected == "有风险站点":
        return status in {"中风险", "高风险", "配置待修复"}
    if selected == "高风险站点":
        return status in {"高风险", "配置待修复"}
    if selected == "停用站点":
        return not preview.enabled
    return selected in status


def save_multi_site_registry_sites(
    sites: list[MultiSiteRegistrySite | dict[str, Any]],
    *,
    project_root: str | Path | None = None,
) -> list[MultiSiteRegistrySite]:
    payloads = [_coerce_record_payload(item) for item in list(sites or [])]
    saved = _ops_feature_hub_compat.save_multi_site_registry_sites(payloads, project_root=project_root)
    normalized: list[MultiSiteRegistrySite] = []
    for item in list(saved or []):
        payload = _coerce_record_payload(item)
        normalized.append(
            MultiSiteRegistrySite(
                site_id=str(payload.get("site_id", "") or ""),
                site_name=str(payload.get("site_name", "") or ""),
                project_root=str(payload.get("project_root", "") or ""),
                enabled=_to_bool(payload.get("enabled", True), True),
                group_name=str(payload.get("group_name", "") or ""),
                note=str(payload.get("note", "") or ""),
            )
        )
    return normalized


def run_multi_site_health_prediction_followups(
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    period_days: int = 30,
    notification_sender: Callable[[str], Any] | None = None,
    notification_hub: Any = None,
    config: Any = None,
    create_inspection_task: bool = True,
) -> list[MultiSiteHealthPredictionFollowupRecord]:
    import yolov8.utils.ops_feature_hub_compat as compat
    from yolov8.utils import ops_multi_site_health

    hub = _feature_hub()
    bindings = {
        "generate_multi_site_health_predictions": hub.generate_multi_site_health_predictions,
        "list_multi_site_health_prediction_followups": hub.list_multi_site_health_prediction_followups,
        "list_multi_site_registry_sites": hub.list_multi_site_registry_sites,
        "run_field_inspection_template": hub.run_field_inspection_template,
        "_get_project_root": _get_project_root,
    }
    delegate_modules = {
        "yolov8.utils.ops_feature_hub_compat",
        "yolov8.utils.ops_feature_hub_compat_delegates",
    }
    patched_names = [
        name
        for name, value in bindings.items()
        if not (
            getattr(value, "__module__", "") in delegate_modules
            and getattr(value, "__name__", "") == name
        )
    ]
    previous_compat = {name: getattr(compat, name, None) for name in patched_names}
    previous_health = {name: getattr(ops_multi_site_health, name, None) for name in patched_names}
    for name in patched_names:
        setattr(compat, name, bindings[name])
        setattr(ops_multi_site_health, name, bindings[name])
    try:
        return ops_multi_site_health.run_multi_site_health_prediction_followups(
            project_root=project_root,
            site_group=site_group,
            period_days=period_days,
            notification_sender=notification_sender,
            notification_hub=notification_hub,
            config=config,
            create_inspection_task=create_inspection_task,
        )
    finally:
        for name, previous in previous_compat.items():
            if previous is not None:
                setattr(compat, name, previous)
        for name, previous in previous_health.items():
            if previous is not None:
                setattr(ops_multi_site_health, name, previous)


def process_multi_site_batch_queue(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    validate_runner=None,
    concurrency_limit: int = 1,
    resource_guard=None,
) -> list[MultiSiteBatchQueueItem]:
    import yolov8.utils.ops_feature_hub_compat as compat
    from yolov8.utils import ops_multi_site_batch

    hub = _feature_hub()
    execute_multi_site_batch_task = hub.execute_multi_site_batch_task
    check_training_resource_guard = hub.check_training_resource_guard

    previous_compat_executor = getattr(compat, "execute_multi_site_batch_task", None)
    previous_compat_guard = getattr(compat, "check_training_resource_guard", None)
    previous_batch_executor = getattr(ops_multi_site_batch, "execute_multi_site_batch_task", None)
    previous_batch_guard = getattr(ops_multi_site_batch, "check_training_resource_guard", None)
    compat.execute_multi_site_batch_task = execute_multi_site_batch_task
    compat.check_training_resource_guard = check_training_resource_guard
    ops_multi_site_batch.execute_multi_site_batch_task = execute_multi_site_batch_task
    ops_multi_site_batch.check_training_resource_guard = check_training_resource_guard
    try:
        return ops_multi_site_batch.process_multi_site_batch_queue(
            project_root=project_root,
            now=now,
            validate_runner=validate_runner,
            concurrency_limit=concurrency_limit,
            resource_guard=resource_guard,
        )
    finally:
        if previous_compat_executor is not None:
            compat.execute_multi_site_batch_task = previous_compat_executor
        if previous_compat_guard is not None:
            compat.check_training_resource_guard = previous_compat_guard
        if previous_batch_executor is not None:
            ops_multi_site_batch.execute_multi_site_batch_task = previous_batch_executor
        if previous_batch_guard is not None:
            ops_multi_site_batch.check_training_resource_guard = previous_batch_guard


def build_multi_site_topology_snapshot(
    *,
    project_root: str | Path | None = None,
    persist: bool = True,
) -> MultiSiteTopologySnapshot:
    import yolov8.utils.ops_feature_hub_compat as compat
    from yolov8.utils import ops_multi_site_health

    hub = _feature_hub()
    list_multi_site_registry_sites = hub.list_multi_site_registry_sites
    build_multi_site_ops_overview = hub.build_multi_site_ops_overview

    names = ("list_multi_site_registry_sites", "build_multi_site_ops_overview")
    previous_compat = {name: getattr(compat, name, None) for name in names}
    previous_health = {name: getattr(ops_multi_site_health, name, None) for name in names}
    compat.list_multi_site_registry_sites = list_multi_site_registry_sites
    compat.build_multi_site_ops_overview = build_multi_site_ops_overview
    ops_multi_site_health.list_multi_site_registry_sites = list_multi_site_registry_sites
    ops_multi_site_health.build_multi_site_ops_overview = build_multi_site_ops_overview
    try:
        return ops_multi_site_health.build_multi_site_topology_snapshot(project_root=project_root, persist=persist)
    finally:
        for name, previous in previous_compat.items():
            if previous is not None:
                setattr(compat, name, previous)
        for name, previous in previous_health.items():
            if previous is not None:
                setattr(ops_multi_site_health, name, previous)
