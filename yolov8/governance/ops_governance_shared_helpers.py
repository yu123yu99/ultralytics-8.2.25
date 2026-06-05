"""Shared ops governance helper implementations used by compatibility APIs."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    OpsAssetLifecycleRecord,
    OpsCenterStoragePolicy,
    OpsConfigChangeApprovalRecord,
    OpsLedgerAutoSyncState,
    OpsLedgerSQLiteSnapshot,
    OpsQuickFixActionRecord,
    Path,
    _list_records_from_index,
    _now_text,
    _ops_center_dir,
    _ops_governance_path,
    _ops_storage_active_manifest_path,
    _parse_time,
    _read_json,
    _read_list_payload,
    _write_json,
    _write_list_payload,
    asdict,
    datetime,
    export_ops_governance_report,
    get_ops_ledger_auto_sync_state,
    list_field_acceptance_score_reports,
    list_multi_site_batch_report_summaries,
    list_ops_governance_inspection_runs,
    list_ops_periodic_digest_reports,
    run_ops_governance_inspection_once,
    timedelta,
)

__all__ = [
    "_format_bytes",
    "_time_in_window",
    "_ops_storage_category",
    "_default_ops_center_storage_policy",
    "_write_ops_storage_active_manifest",
    "_update_ops_ledger_auto_sync_after_snapshot",
    "_write_ops_config_change_approval_record",
    "_write_ops_quick_fix_action_record",
    "_latest_ops_report_for_type",
    "list_ops_asset_lifecycle_records",
    "_periodic_site_scope_label",
    "_periodic_report_match_site",
    "_next_ops_periodic_digest_run",
]

_COMPAT_NAMES = (
    "Any",
    "OpsAssetLifecycleRecord",
    "OpsCenterStoragePolicy",
    "OpsConfigChangeApprovalRecord",
    "OpsLedgerAutoSyncState",
    "OpsLedgerSQLiteSnapshot",
    "OpsQuickFixActionRecord",
    "Path",
    "_list_records_from_index",
    "_now_text",
    "_ops_center_dir",
    "_ops_governance_path",
    "_ops_storage_active_manifest_path",
    "_parse_time",
    "_read_json",
    "_read_list_payload",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "datetime",
    "export_ops_governance_report",
    "get_ops_ledger_auto_sync_state",
    "list_field_acceptance_score_reports",
    "list_multi_site_batch_report_summaries",
    "list_ops_governance_inspection_runs",
    "list_ops_periodic_digest_reports",
    "run_ops_governance_inspection_once",
    "timedelta",
)

def _format_bytes(size: int | float) -> str:
    value = float(size or 0.0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024.0
    return f"{value:.1f}GB"


def _time_in_window(text: str, start_at: datetime, end_at: datetime) -> bool:
    parsed = _parse_time(str(text or ""))
    if parsed is None:
        return False
    return start_at <= parsed <= end_at


def _ops_storage_category(path: Path, root: Path) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError:
        relative = path
    lower = str(relative).lower()
    if len(relative.parts) == 1 and relative.suffix in {".json", ".jsonl"}:
        return "活跃台账"
    if "batch" in lower:
        return "批量任务"
    if "health" in lower or "camera" in lower or "stability" in lower:
        return "健康监控"
    if "validation" in lower or "acceptance" in lower or "report" in lower:
        return "报告留档"
    if "diagnostic" in lower or "backup" in lower:
        return "诊断与备份"
    return "其他"


def _default_ops_center_storage_policy(now: datetime | None = None) -> OpsCenterStoragePolicy:
    current = now or datetime.now()
    return OpsCenterStoragePolicy(
        policy_id=f"ops_storage_policy_{current.strftime('%Y%m%d_%H%M%S_%f')}",
        updated_at=_now_text(current),
        retention_days=30,
        archive_retention_days=120,
        hot_index_limit=200,
        cleanup_enabled=True,
        compress=True,
        notes=[
            "热层默认保留近 30 天活跃文件，并额外保留在线索引文件。",
            "冷层归档默认保留 120 天，支持后续按层恢复。",
        ],
    )


def _write_ops_storage_active_manifest(
    *,
    root: Path,
    hot_files: list[dict[str, Any]],
    latest_tiering_id: str,
    latest_archive_dir: str,
    policy: OpsCenterStoragePolicy,
) -> None:
    previous = _read_json(_ops_storage_active_manifest_path(root), {})
    active_layers = list(previous.get("active_layers") or [])
    active_layers = [
        item for item in active_layers
        if str(item.get("tiering_id", "") or "") != str(latest_tiering_id)
    ]
    active_layers.insert(
        0,
        {
            "tiering_id": latest_tiering_id,
            "archive_dir": latest_archive_dir,
            "activated_at": _now_text(),
            "layer_type": "cold_archive",
        },
    )
    payload = {
        "updated_at": _now_text(),
        "retention_days": policy.retention_days,
        "hot_index_limit": policy.hot_index_limit,
        "hot_files": hot_files,
        "active_layers": active_layers[:20],
    }
    _write_json(_ops_storage_active_manifest_path(root), payload)


def _update_ops_ledger_auto_sync_after_snapshot(
    root: Path,
    snapshot: OpsLedgerSQLiteSnapshot,
    *,
    status: str,
    error: str = "",
) -> OpsLedgerAutoSyncState:
    payload = _read_json(_ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    current = asdict(get_ops_ledger_auto_sync_state(project_root=root))
    current.update(
        {
            "last_sync_at": snapshot.generated_at,
            "last_snapshot_id": snapshot.snapshot_id,
            "last_record_count": int(snapshot.record_count),
            "last_status": status,
            "last_error": error,
            "pending_reason": "",
            "updated_at": _now_text(),
        }
    )
    payload["ledger_auto_sync"] = current
    payload["updated_at"] = _now_text()
    _write_json(_ops_governance_path(root), payload)
    return OpsLedgerAutoSyncState(**current)


def _write_ops_config_change_approval_record(root: Path, record: OpsConfigChangeApprovalRecord) -> OpsConfigChangeApprovalRecord:
    path_text = str(record.json_path or "").strip()
    if path_text:
        path = Path(path_text)
    else:
        path = _ops_center_dir(root) / "governance" / "config_approvals" / f"{record.approval_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record.json_path = str(path)
    lines = [
        "# 配置变更审批预演闭环",
        "",
        f"- 审批编号：{record.approval_id}",
        f"- 创建时间：{record.created_at}",
        f"- 更新时间：{record.updated_at}",
        f"- 变更类型：{record.change_type}",
        f"- 目标：{record.target or '-'}",
        f"- 风险级别：{record.risk_level}",
        f"- 状态：{record.status}",
        f"- 预演摘要：{record.preview_summary or '-'}",
        f"- 执行复盘：{record.execution_summary or '-'}",
        f"- 关联复盘：{record.review_report_id or '-'}",
        "",
        "## 审批留痕",
        *([f"- {item}" for item in record.decision_log] or ["- 暂无审批留痕。"]),
        "",
        "## 建议",
        *([f"- {item}" for item in record.suggestions] or ["- 按审批结论执行，并保留现场复盘记录。"]),
    ]
    markdown_path = Path(record.markdown_path) if record.markdown_path else path.with_suffix(".md")
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record.markdown_path = str(markdown_path)
    _write_json(path, asdict(record))
    rows = _read_list_payload(_ops_governance_path(root), "config_change_approvals")
    rows = [row for row in rows if not isinstance(row, dict) or str(row.get("approval_id")) != record.approval_id]
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "config_change_approvals", rows[:120])
    return record


def _write_ops_quick_fix_action_record(root: Path, record: OpsQuickFixActionRecord) -> OpsQuickFixActionRecord:
    rows = _read_list_payload(_ops_governance_path(root), "quick_fix_action_records")
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "quick_fix_action_records", rows[:200])
    return record


def _latest_ops_report_for_type(root: Path, report_type: str) -> tuple[str, str, str]:
    text = str(report_type or "").strip()
    if text in {"治理日报", "治理报告"}:
        runs = list_ops_governance_inspection_runs(project_root=root, limit=1)
        if not runs:
            run_ops_governance_inspection_once(project_root=root, deliver_to_inbox=False, reason="报告订阅补生成")
            runs = list_ops_governance_inspection_runs(project_root=root, limit=1)
        item = runs[0] if runs else None
        return (getattr(item, "run_id", ""), getattr(item, "markdown_path", ""), getattr(item, "summary", "")) if item else ("", "", "暂无治理日报。")
    if text in {"周报月报", "周报", "月报"}:
        reports = list_ops_periodic_digest_reports(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (getattr(item, "report_id", ""), getattr(item, "markdown_path", ""), getattr(item, "period_label", "暂无周报/月报。")) if item else ("", "", "暂无周报/月报。")
    if text in {"验收报告", "验收评分"}:
        reports = list_field_acceptance_score_reports(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (getattr(item, "report_id", ""), getattr(item, "markdown_path", ""), getattr(item, "summary", "暂无验收报告。")) if item else ("", "", "暂无验收报告。")
    if text in {"批量任务报告", "批量报告"}:
        reports = list_multi_site_batch_report_summaries(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (getattr(item, "summary_id", "") or getattr(item, "report_id", ""), getattr(item, "report_path", "") or getattr(item, "markdown_path", ""), getattr(item, "summary", "暂无批量任务报告。")) if item else ("", "", "暂无批量任务报告。")
    bundle = export_ops_governance_report(project_root=root)
    return bundle.report_id, bundle.markdown_path, bundle.summary


def list_ops_asset_lifecycle_records(
    *,
    project_root: str | Path | None = None,
    asset_type: str = "",
    status: str = "",
    query: str = "",
    limit: int | None = None,
) -> list[OpsAssetLifecycleRecord]:
    records = _list_records_from_index(_ops_governance_path(project_root), "asset_lifecycle_records", OpsAssetLifecycleRecord)
    type_text = str(asset_type or "").strip()
    if type_text and type_text not in {"全部", "all"}:
        records = [item for item in records if item.asset_type == type_text]
    status_text = str(status or "").strip()
    if status_text and status_text not in {"全部", "all"}:
        records = [item for item in records if item.status == status_text]
    query_text = str(query or "").strip().lower()
    if query_text:
        records = [
            item for item in records
            if query_text in " ".join([item.asset_key, item.asset_name, item.summary, item.source, " ".join(item.relation_keys)]).lower()
        ]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def _periodic_site_scope_label(site_filter: str) -> str:
    text = str(site_filter or "").strip()
    if not text:
        return "全部站点"
    if text.startswith("site:"):
        return f"站点 {text.split(':', 1)[1]}"
    if text.startswith("group:"):
        return f"区域 {text.split(':', 1)[1]}"
    return text


def _periodic_report_match_site(record: Any, site_filter: str) -> bool:
    target = str(site_filter or "").strip()
    if not target:
        return True
    if target.startswith("site:"):
        site_id = target.split(":", 1)[1]
        return site_id in {
            str(getattr(record, "site_id", "") or ""),
            str(getattr(record, "camera_id", "") or ""),
        } or site_id in str(getattr(record, "dataset_path", "") or "")
    if target.startswith("group:"):
        group_name = target.split(":", 1)[1]
        return group_name == str(getattr(record, "group_name", "") or "")
    haystack = "\n".join(
        [
            str(getattr(record, "site_id", "") or ""),
            str(getattr(record, "site_name", "") or ""),
            str(getattr(record, "group_name", "") or ""),
            str(getattr(record, "camera_id", "") or ""),
            str(getattr(record, "camera_label", "") or ""),
            str(getattr(record, "dataset_path", "") or ""),
        ]
    )
    return target in haystack


def _next_ops_periodic_digest_run(hour: int, minute: int, now: datetime | None = None) -> datetime:
    current = now or datetime.now()
    target = current.replace(
        hour=max(0, min(int(hour), 23)),
        minute=max(0, min(int(minute), 59)),
        second=0,
        microsecond=0,
    )
    if target <= current:
        target += timedelta(days=1)
    return target


