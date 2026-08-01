"""现场资产生命周期领域模块。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from yolov8.utils.ops_feature_hub import (
        OpsAssetLifecycleDiffRecord,
        OpsAssetLifecycleRecord,
        OpsAssetLifecycleSnapshotRecord,
    )


class _HubProxy:
    def __getattr__(self, name: str):
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _HubProxy()


def __getattr__(name: str):
    if name in {
        "OpsAssetLifecycleRecord",
        "OpsAssetLifecycleSnapshotRecord",
        "OpsAssetLifecycleDiffRecord",
    }:
        return getattr(_hub, name)
    raise AttributeError(name)


def _build_ops_asset_lifecycle_records_from_sources(
    *,
    project_root: str | Path | None = None,
) -> list[OpsAssetLifecycleRecord]:
    """统一扫描摄像头、模型、数据集、备份和策略，生成现场资产生命周期台账。"""

    _get_project_root = _hub._get_project_root
    _now_text = _hub._now_text
    _sha1_text = _hub._sha1_text
    _write_list_payload = _hub._write_list_payload
    _ops_governance_path = _hub._ops_governance_path
    OpsAssetLifecycleRecord = _hub.OpsAssetLifecycleRecord
    list_unified_models = _hub.list_unified_models
    list_camera_inference_policies = _hub.list_camera_inference_policies
    list_dataset_version_snapshots = _hub.list_dataset_version_snapshots
    list_site_backup_records = _hub.list_site_backup_records
    list_ops_policy_rules = _hub.list_ops_policy_rules

    root = _get_project_root(project_root)
    now_text = _now_text()
    records: list[OpsAssetLifecycleRecord] = []

    def add(asset_type: str, key: str, name: str, status: str, summary: str, version: str = "", source: str = "", relations: list[str] | None = None, updated_at: str = "") -> None:
        asset_id = f"ops_asset_{_sha1_text('|'.join([asset_type, key or name]))[:16]}"
        records.append(
            OpsAssetLifecycleRecord(
                asset_id=asset_id,
                asset_type=asset_type,
                asset_key=key or name,
                asset_name=name or key,
                status=status,
                created_at=updated_at or now_text,
                updated_at=updated_at or now_text,
                version=version,
                source=source,
                relation_keys=list(relations or []),
                timeline=[{"时间": updated_at or now_text, "事件": summary}],
                summary=summary,
            )
        )

    for model in list_unified_models(project_root=root):
        add(
            "模型",
            str(getattr(model, "relative_path", "") or getattr(model, "path", "") or getattr(model, "name", "")),
            str(getattr(model, "name", "") or Path(str(getattr(model, "path", ""))).name),
            "默认" if bool(getattr(model, "is_prediction_default", False) or getattr(model, "is_training_default", False)) else "在库",
            f"模型来源：{getattr(model, 'source', '') or '统一模型库'}。",
            version=str(getattr(model, "version", "") or getattr(model, "task_type", "") or ""),
            source=str(getattr(model, "source", "") or "model_library"),
            updated_at=str(getattr(model, "updated_at", "") or getattr(model, "created_at", "") or now_text),
        )
    for policy in list_camera_inference_policies(project_root=root):
        add(
            "摄像头",
            str(getattr(policy, "camera_id", "") or ""),
            str(getattr(policy, "camera_label", "") or getattr(policy, "camera_id", "") or ""),
            "启用" if bool(getattr(policy, "enabled", False)) else "停用",
            f"绑定模型：{getattr(policy, 'model_path', '') or '-'}。",
            source=str(getattr(policy, "source", "") or "camera_policy"),
            relations=[str(getattr(policy, "model_path", "") or "")],
        )
    for dataset in list_dataset_version_snapshots(project_root=root)[:80]:
        add(
            "数据集",
            str(getattr(dataset, "snapshot_id", "") or getattr(dataset, "dataset_path", "") or ""),
            str(getattr(dataset, "dataset_name", "") or getattr(dataset, "dataset_path", "") or "数据集快照"),
            "已快照",
            str(getattr(dataset, "summary", "") or "数据集版本快照已记录。"),
            version=str(getattr(dataset, "version", "") or ""),
            source=str(getattr(dataset, "dataset_path", "") or ""),
            updated_at=str(getattr(dataset, "created_at", "") or getattr(dataset, "generated_at", "") or now_text),
        )
    for backup in list_site_backup_records(project_root=root)[:80]:
        add(
            "备份",
            str(getattr(backup, "backup_id", "") or ""),
            str(getattr(backup, "name", "") or getattr(backup, "backup_id", "") or "站点备份"),
            "可恢复",
            str(getattr(backup, "summary", "") or "站点备份已生成。"),
            source=str(getattr(backup, "zip_path", "") or getattr(backup, "backup_zip_path", "") or ""),
            updated_at=str(getattr(backup, "created_at", "") or now_text),
        )
    for rule in list_ops_policy_rules(project_root=root)[:80]:
        add(
            "策略",
            str(getattr(rule, "rule_id", "") or getattr(rule, "name", "") or ""),
            str(getattr(rule, "name", "") or getattr(rule, "rule_name", "") or "运维策略"),
            "启用" if bool(getattr(rule, "enabled", True)) else "停用",
            str(getattr(rule, "description", "") or getattr(rule, "summary", "") or "运维策略规则。"),
            source="ops_policy",
            updated_at=str(getattr(rule, "updated_at", "") or now_text),
        )
    rows = [asdict(item) for item in records]
    _write_list_payload(_ops_governance_path(root), "asset_lifecycle_records", rows[:300])
    return records


def list_ops_asset_lifecycle_records(
    *,
    project_root: str | Path | None = None,
    asset_type: str = "",
    status: str = "",
    query: str = "",
    limit: int | None = None,
) -> list[_hub.OpsAssetLifecycleRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "asset_lifecycle_records", _hub.OpsAssetLifecycleRecord)
    type_text = str(asset_type or "").strip()
    if type_text and type_text not in {"全部", "all"}:
        records = [item for item in records if item.asset_type == type_text]
    status_text = str(status or "").strip()
    if status_text and status_text not in {"全部", "all"}:
        records = [item for item in records if item.status == status_text]
    query_text = str(query or "").strip().lower()
    if query_text:
        records = [
            item
            for item in records
            if query_text in " ".join([item.asset_key, item.asset_name, item.summary, item.source, " ".join(item.relation_keys)]).lower()
        ]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def build_ops_asset_lifecycle_snapshot(
    *,
    project_root: str | Path | None = None,
) -> list[_hub.OpsAssetLifecycleRecord]:
    root = _hub._get_project_root(project_root)
    records = _hub._build_ops_asset_lifecycle_records_core(project_root=root)
    snapshot_id = (
        "ops_asset_snapshot_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:12]}"
    )
    markdown_path = _hub._phase16_summary_path(root, "asset_lifecycle", snapshot_id, "md")
    json_path = _hub._phase16_summary_path(root, "asset_lifecycle", snapshot_id, "json")
    asset_types = sorted({item.asset_type for item in records})
    summary = f"本次共采集 {len(records)} 条资产记录，覆盖 {len(asset_types)} 类资产。"
    _hub._phase16_write_markdown(
        markdown_path,
        "资产生命周期快照",
        [
            f"- 快照编号：{snapshot_id}",
            f"- 生成时间：{_hub._now_text()}",
            f"- 资产数量：{len(records)}",
            f"- 资产类型：{'、'.join(asset_types) if asset_types else '-'}",
            f"- 摘要：{summary}",
        ],
    )
    snapshot = _hub.OpsAssetLifecycleSnapshotRecord(
        snapshot_id=snapshot_id,
        generated_at=_hub._now_text(),
        asset_count=len(records),
        asset_types=asset_types,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, {"snapshot": asdict(snapshot), "records": [asdict(item) for item in records]})
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "asset_lifecycle_snapshots")
    rows.insert(0, asdict(snapshot))
    _hub._write_list_payload(_hub._ops_governance_path(root), "asset_lifecycle_snapshots", rows[:120])
    return records


def capture_ops_asset_lifecycle_snapshot(
    *,
    project_root: str | Path | None = None,
) -> list[_hub.OpsAssetLifecycleRecord]:
    return build_ops_asset_lifecycle_snapshot(project_root=project_root)


def list_ops_asset_lifecycle_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[_hub.OpsAssetLifecycleSnapshotRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "asset_lifecycle_snapshots", _hub.OpsAssetLifecycleSnapshotRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def compare_ops_asset_lifecycle_snapshots(
    *,
    project_root: str | Path | None = None,
) -> _hub.OpsAssetLifecycleDiffRecord:
    root = _hub._get_project_root(project_root)
    snapshots = list_ops_asset_lifecycle_snapshots(project_root=root, limit=2)
    if len(snapshots) < 2:
        build_ops_asset_lifecycle_snapshot(project_root=root)
        snapshots = list_ops_asset_lifecycle_snapshots(project_root=root, limit=2)
    if len(snapshots) < 2:
        raise ValueError("至少需要两次资产快照才能进行对比。")
    current_snapshot, previous_snapshot = snapshots[0], snapshots[1]
    current_payload = _hub._read_json(Path(current_snapshot.json_path), {})
    previous_payload = _hub._read_json(Path(previous_snapshot.json_path), {})
    current_records = [_hub.OpsAssetLifecycleRecord(**item) for item in list(current_payload.get("records") or []) if isinstance(item, dict)]
    previous_records = [_hub.OpsAssetLifecycleRecord(**item) for item in list(previous_payload.get("records") or []) if isinstance(item, dict)]
    current_map = {f"{item.asset_type}:{item.asset_key}": item for item in current_records}
    previous_map = {f"{item.asset_type}:{item.asset_key}": item for item in previous_records}
    added_items = [
        {"asset_type": item.asset_type, "asset_name": item.asset_name, "status": item.status}
        for key, item in current_map.items()
        if key not in previous_map
    ]
    removed_items = [
        {"asset_type": item.asset_type, "asset_name": item.asset_name, "status": item.status}
        for key, item in previous_map.items()
        if key not in current_map
    ]
    changed_items: list[dict[str, Any]] = []
    for key, current_record in current_map.items():
        previous_record = previous_map.get(key)
        if previous_record is None:
            continue
        if (
            current_record.status != previous_record.status
            or current_record.version != previous_record.version
            or current_record.summary != previous_record.summary
            or current_record.source != previous_record.source
            or current_record.updated_at != previous_record.updated_at
            or current_record.relation_keys != previous_record.relation_keys
            or current_record.timeline != previous_record.timeline
        ):
            changed_items.append(
                {
                    "asset_type": current_record.asset_type,
                    "asset_name": current_record.asset_name,
                    "before_status": previous_record.status,
                    "after_status": current_record.status,
                    "before_summary": previous_record.summary,
                    "after_summary": current_record.summary,
                }
            )
    diff_id = (
        "ops_asset_diff_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:12]}"
    )
    markdown_path = _hub._phase16_summary_path(root, "asset_lifecycle", diff_id, "md")
    json_path = _hub._phase16_summary_path(root, "asset_lifecycle", diff_id, "json")
    summary = f"新增 {len(added_items)} 项，变更 {len(changed_items)} 项，移除 {len(removed_items)} 项。"
    _hub._phase16_write_markdown(
        markdown_path,
        "资产生命周期差异对比",
        [
            f"- 当前快照：{current_snapshot.snapshot_id}",
            f"- 对比快照：{previous_snapshot.snapshot_id}",
            f"- 摘要：{summary}",
        ],
    )
    diff = _hub.OpsAssetLifecycleDiffRecord(
        diff_id=diff_id,
        generated_at=_hub._now_text(),
        current_snapshot_id=current_snapshot.snapshot_id,
        previous_snapshot_id=previous_snapshot.snapshot_id,
        added_count=len(added_items),
        removed_count=len(removed_items),
        changed_count=len(changed_items),
        summary=summary,
        added_items=added_items,
        removed_items=removed_items,
        changed_items=changed_items,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(diff))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "asset_lifecycle_diffs")
    rows.insert(0, asdict(diff))
    _hub._write_list_payload(_hub._ops_governance_path(root), "asset_lifecycle_diffs", rows[:120])
    return diff


def list_ops_asset_lifecycle_diffs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[_hub.OpsAssetLifecycleDiffRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "asset_lifecycle_diffs", _hub.OpsAssetLifecycleDiffRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "OpsAssetLifecycleRecord",
    "OpsAssetLifecycleSnapshotRecord",
    "OpsAssetLifecycleDiffRecord",
    "build_ops_asset_lifecycle_snapshot",
    "list_ops_asset_lifecycle_records",
    "capture_ops_asset_lifecycle_snapshot",
    "list_ops_asset_lifecycle_snapshots",
    "compare_ops_asset_lifecycle_snapshots",
    "list_ops_asset_lifecycle_diffs",
]
