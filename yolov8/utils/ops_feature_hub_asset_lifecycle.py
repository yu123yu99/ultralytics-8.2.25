"""Asset lifecycle adapters for the ops feature hub facade."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from yolov8.utils.ops_feature_hub_compat_core import _get_project_root, _ops_governance_path, _write_list_payload
from yolov8.utils.ops_feature_hub_payloads import _coerce_record_payload
from yolov8.utils.ops_feature_hub_records import OpsAssetLifecycleRecord
from yolov8.utils.ops_operator import resolve_ops_operator

__all__ = ["_build_ops_asset_lifecycle_records_core"]

def _build_ops_asset_lifecycle_records_core(
    *,
    project_root: str | Path | None = None,
) -> list[OpsAssetLifecycleRecord]:
    from yolov8.utils.ops_asset import _build_ops_asset_lifecycle_records_from_sources

    root = _get_project_root(project_root)
    legacy_records = _build_ops_asset_lifecycle_records_from_sources(project_root=root)
    default_owner = resolve_ops_operator()
    normalized: list[OpsAssetLifecycleRecord] = []
    for item in list(legacy_records or []):
        payload = _coerce_record_payload(item)
        normalized.append(
            OpsAssetLifecycleRecord(
                asset_id=str(payload.get("asset_id", "") or ""),
                asset_type=str(payload.get("asset_type", "") or ""),
                asset_key=str(payload.get("asset_key", "") or ""),
                asset_name=str(payload.get("asset_name", "") or ""),
                status=str(payload.get("status", "") or "在用"),
                created_at=str(payload.get("created_at", "") or ""),
                updated_at=str(payload.get("updated_at", "") or ""),
                version=str(payload.get("version", "") or ""),
                source=str(payload.get("source", "") or ""),
                owner=str(payload.get("owner", "") or default_owner),
                relation_keys=[str(value) for value in list(payload.get("relation_keys", []) or [])],
                timeline=list(payload.get("timeline", []) or []),
                summary=str(payload.get("summary", "") or ""),
            )
        )
    _write_list_payload(_ops_governance_path(root), "asset_lifecycle_records", [asdict(item) for item in normalized[:300]])
    return normalized
