from __future__ import annotations

import math
import shutil
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsCenterStoragePolicy,
    OpsCenterStorageRestoreRecord,
    OpsCenterStorageTieringRecord,
    OpsLedgerIndexRepairRecord,
    OpsLedgerSlowQueryRecord,
)


class _HubProxy:
    def __getattr__(self, name: str) -> Any:
        return getattr(import_module("yolov8.utils.ops_feature_hub"), name)


_hub = _HubProxy()


def _positive_int(value: object, default: int, minimum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        number = default
    return max(number, minimum)


def _optional_positive_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _finite_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _non_negative_int(value: object, default: int = 0) -> int:
    try:
        number = int(_finite_float(value, float(default)))
    except (TypeError, ValueError, OverflowError):
        number = default
    return max(number, 0)


def _safe_filters(filters: object) -> dict[str, Any]:
    return filters if isinstance(filters, dict) else {}


def _safe_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "unknown", "none", "null", "n/a", "na", "-", "未知"}:
        return default
    if text in {"1", "true", "yes", "y", "on", "enabled", "是", "启用", "开启"}:
        return True
    if text in {"0", "false", "no", "n", "off", "disabled", "否", "禁用", "关闭"}:
        return False
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return default
    return bool(number) if math.isfinite(number) else default


def _safe_notes(notes: object) -> list[str]:
    if not isinstance(notes, (list, tuple)):
        return []
    return [str(item).strip() for item in notes if str(item or "").strip()]


def _safe_note(note: object) -> str:
    return "" if note is None else str(note).strip()


def _default_ops_center_storage_policy_impl(now: datetime | None = None) -> OpsCenterStoragePolicy:
    current = now or datetime.now()
    return OpsCenterStoragePolicy(
        policy_id=f"ops_storage_policy_{current.strftime('%Y%m%d_%H%M%S_%f')}",
        updated_at=_hub._now_text(current),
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


def _get_ops_center_storage_policy_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsCenterStoragePolicy:
    root = _hub._get_project_root(project_root)
    path = _hub._ops_storage_policy_path(root)
    payload = _hub._read_json(path, {})
    if isinstance(payload, dict) and payload.get("policy_id"):
        try:
            return OpsCenterStoragePolicy(**payload)
        except TypeError:
            pass
    policy = _default_ops_center_storage_policy_impl()
    path.parent.mkdir(parents=True, exist_ok=True)
    _hub._write_json(path, asdict(policy))
    return policy


def _set_ops_center_storage_policy_impl(
    *,
    project_root: str | Path | None = None,
    retention_days: int | None = None,
    archive_retention_days: int | None = None,
    hot_index_limit: int | None = None,
    cleanup_enabled: bool | None = None,
    compress: bool | None = None,
    note: str = "",
) -> OpsCenterStoragePolicy:
    root = _hub._get_project_root(project_root)
    current = _get_ops_center_storage_policy_impl(project_root=root)
    notes = _safe_notes(current.notes)
    note_text = _safe_note(note)
    if note_text:
        notes.insert(0, note_text)
    updated = OpsCenterStoragePolicy(
        policy_id=current.policy_id,
        updated_at=_hub._now_text(),
        retention_days=_positive_int(
            retention_days if retention_days is not None else current.retention_days,
            current.retention_days,
            1,
        ),
        archive_retention_days=_positive_int(
            archive_retention_days if archive_retention_days is not None else current.archive_retention_days,
            current.archive_retention_days,
            7,
        ),
        hot_index_limit=_positive_int(
            hot_index_limit if hot_index_limit is not None else current.hot_index_limit,
            current.hot_index_limit,
            20,
        ),
        cleanup_enabled=_safe_bool(cleanup_enabled, bool(current.cleanup_enabled)),
        compress=_safe_bool(compress, bool(current.compress)),
        notes=notes[:8],
    )
    _hub._write_json(_hub._ops_storage_policy_path(root), asdict(updated))
    return updated


def _write_ops_storage_active_manifest_impl(
    *,
    root: Path,
    hot_files: list[dict[str, Any]],
    latest_tiering_id: str,
    latest_archive_dir: str,
    policy: OpsCenterStoragePolicy,
) -> None:
    previous = _hub._read_json(_hub._ops_storage_active_manifest_path(root), {})
    raw_layers = previous.get("active_layers") if isinstance(previous, dict) else []
    active_layers = [item for item in raw_layers if isinstance(item, dict)] if isinstance(raw_layers, list) else []
    active_layers = [item for item in active_layers if str(item.get("tiering_id", "") or "") != str(latest_tiering_id)]
    active_layers.insert(
        0,
        {
            "tiering_id": latest_tiering_id,
            "archive_dir": latest_archive_dir,
            "activated_at": _hub._now_text(),
            "layer_type": "cold_archive",
        },
    )
    payload = {
        "updated_at": _hub._now_text(),
        "retention_days": policy.retention_days,
        "hot_index_limit": policy.hot_index_limit,
        "hot_files": hot_files,
        "active_layers": active_layers[:20],
    }
    _hub._write_json(_hub._ops_storage_active_manifest_path(root), payload)


def _run_ops_center_storage_tiering_impl(
    *,
    project_root: str | Path | None = None,
    retention_days: int | None = None,
    compress: bool | None = None,
) -> OpsCenterStorageTieringRecord:
    policy = _get_ops_center_storage_policy_impl(project_root=project_root)
    resolved_retention_days = _positive_int(
        retention_days if retention_days is not None else policy.retention_days,
        policy.retention_days,
        1,
    )
    resolved_compress = _safe_bool(compress, bool(policy.compress))
    root = _hub._ops_center_dir(project_root)
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    cutoff = now - timedelta(days=resolved_retention_days)
    tiering_id = f"ops_tiering_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    archive_dir = root / "archive" / tiering_id
    archive_dir.mkdir(parents=True, exist_ok=True)

    hot_file_total = 0
    cold_file_total = 0
    hot_bytes = 0
    cold_bytes = 0
    category_totals: dict[str, int] = {}
    cold_samples: list[str] = []
    hot_index_entries: list[dict[str, Any]] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if not relative.parts or relative.parts[0] == "archive":
            continue
        if path.name in {
            _hub._OPS_STORAGE_TIERING_FILE,
            _hub._OPS_STORAGE_POLICY_FILE,
            _hub._OPS_STORAGE_RESTORE_FILE,
            _hub._OPS_STORAGE_ACTIVE_MANIFEST_FILE,
        }:
            continue
        is_active_index = len(relative.parts) == 1 and path.suffix in {".json", ".jsonl"}
        category = _hub._ops_storage_category(path, root)
        category_totals[category] = int(category_totals.get(category, 0) or 0) + 1
        file_size = int(path.stat().st_size or 0)
        modified_at = datetime.fromtimestamp(path.stat().st_mtime)
        if is_active_index or modified_at >= cutoff:
            hot_file_total += 1
            hot_bytes += file_size
            hot_index_entries.append(
                {
                    "path": str(relative),
                    "bytes": file_size,
                    "modified_at": _hub._now_text(modified_at),
                    "category": category,
                    "active_index": is_active_index,
                }
            )
            continue
        target = archive_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        cold_file_total += 1
        cold_bytes += file_size
        if len(cold_samples) < 12:
            cold_samples.append(str(relative))

    archive_zip_path = ""
    if resolved_compress and cold_file_total > 0:
        zip_path = archive_dir.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in archive_dir.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(archive_dir))
        archive_zip_path = str(zip_path)

    markdown_path = archive_dir / "冷热分层报告.md"
    json_path = archive_dir / "冷热分层报告.json"
    notes = [
        f"热层保留近 {resolved_retention_days} 天文件和活跃索引，避免影响当前 GUI 打开历史记录。",
        "冷层当前采用兼容归档方式：复制到 archive 并生成压缩包，不直接迁移在线原始文件。",
    ]
    lines = [
        "# ops_center 数据冷热分层报告",
        "",
        f"- 执行时间：{_hub._now_text(now)}",
        f"- 保留策略：近 {resolved_retention_days} 天 + 活跃台账常驻热层",
        f"- 热层文件：{hot_file_total} 个，总 {_hub._format_bytes(hot_bytes)}",
        f"- 冷层文件：{cold_file_total} 个，总 {_hub._format_bytes(cold_bytes)}",
        f"- 归档目录：{archive_dir}",
        f"- 压缩包：{archive_zip_path or '未生成'}",
        "",
        "## 类别分布",
    ]
    for name, total in sorted(category_totals.items(), key=lambda item: item[0]):
        lines.append(f"- {name}：{total} 个")
    lines.extend(["", "## 归档说明", *[f"- {item}" for item in notes], "", "## 冷层样例"])
    lines.extend([f"- {item}" for item in cold_samples] or ["- 本次没有达到冷层阈值的文件。"])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    hot_index_entries = sorted(
        hot_index_entries,
        key=lambda item: _hub._sort_time_key(str(item.get("modified_at", ""))),
        reverse=True,
    )[: _positive_int(policy.hot_index_limit, 200, 20)]
    _write_ops_storage_active_manifest_impl(
        root=root,
        hot_files=hot_index_entries,
        latest_tiering_id=tiering_id,
        latest_archive_dir=str(archive_dir),
        policy=policy,
    )

    record = OpsCenterStorageTieringRecord(
        tiering_id=tiering_id,
        created_at=_hub._now_text(now),
        retention_days=resolved_retention_days,
        hot_file_total=hot_file_total,
        cold_file_total=cold_file_total,
        hot_bytes=hot_bytes,
        cold_bytes=cold_bytes,
        archive_dir=str(archive_dir),
        archive_zip_path=archive_zip_path,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        category_totals=category_totals,
        notes=notes,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_storage_tiering_path(project_root), "records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_storage_tiering_path(project_root), "records", rows[:100])
    if policy.cleanup_enabled:
        _run_ops_center_history_cleanup_impl(project_root=project_root, archive_retention_days=policy.archive_retention_days)
    return record


def _list_ops_center_storage_tiering_records_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterStorageTieringRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_storage_tiering_path(project_root),
        "records",
        OpsCenterStorageTieringRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    normalized_limit = _optional_positive_int(limit)
    return records[:normalized_limit] if normalized_limit else records


def _run_ops_center_history_cleanup_impl(
    *,
    project_root: str | Path | None = None,
    archive_retention_days: int | None = None,
    keep_latest: int = 2,
) -> dict[str, Any]:
    root = _hub._ops_center_dir(project_root)
    root.mkdir(parents=True, exist_ok=True)
    policy = _get_ops_center_storage_policy_impl(project_root=project_root)
    retention = _positive_int(
        archive_retention_days if archive_retention_days is not None else policy.archive_retention_days,
        policy.archive_retention_days,
        7,
    )
    safe_keep_latest = _positive_int(keep_latest, 0, 0)
    cutoff = datetime.now() - timedelta(days=retention)
    archive_root = root / "archive"
    restore_root = root / "restored_layers"
    removed_paths: list[str] = []
    kept_layers: list[str] = []

    def eligible_directories(base_dir: Path) -> list[Path]:
        if not base_dir.is_dir():
            return []
        return sorted(
            [item for item in base_dir.iterdir() if item.is_dir()],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )

    for index, directory in enumerate(eligible_directories(archive_root)):
        modified = datetime.fromtimestamp(directory.stat().st_mtime)
        if index < safe_keep_latest or modified >= cutoff:
            kept_layers.append(directory.name)
            continue
        shutil.rmtree(directory, ignore_errors=True)
        removed_paths.append(str(directory))
        zip_path = directory.with_suffix(".zip")
        if zip_path.is_file():
            zip_path.unlink(missing_ok=True)
            removed_paths.append(str(zip_path))

    for index, directory in enumerate(eligible_directories(restore_root)):
        modified = datetime.fromtimestamp(directory.stat().st_mtime)
        if index < 1 or modified >= cutoff:
            continue
        shutil.rmtree(directory, ignore_errors=True)
        removed_paths.append(str(directory))

    cleanup_id = f"ops_cleanup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    cleanup_dir = archive_root / cleanup_id
    cleanup_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = cleanup_dir / "历史清理报告.md"
    json_path = cleanup_dir / "历史清理报告.json"
    lines = [
        "# ops_center 历史清理报告",
        "",
        f"- 执行时间：{_hub._now_text()}",
        f"- 清理阈值：归档层保留最近 {retention} 天",
        f"- 保留最新层数：{safe_keep_latest}",
        f"- 清理数量：{len(removed_paths)}",
        "",
        "## 保留层",
    ]
    lines.extend([f"- {item}" for item in kept_layers] or ["- 当前没有已保留归档层。"])
    lines.extend(["", "## 已清理路径"])
    lines.extend([f"- {item}" for item in removed_paths] or ["- 本次没有命中可清理的历史层。"])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    payload = {
        "cleanup_id": cleanup_id,
        "created_at": _hub._now_text(),
        "archive_retention_days": retention,
        "removed_paths": removed_paths,
        "kept_layers": kept_layers,
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
    }
    _hub._write_json(json_path, payload)
    return payload


def _restore_ops_center_archive_bundle_impl(
    tiering_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsCenterStorageRestoreRecord:
    root = _hub._get_project_root(project_root)
    tiering_id_text = str(tiering_id or "").strip()
    if not tiering_id_text:
        raise ValueError("tiering_id must be a non-empty string")
    records = _list_ops_center_storage_tiering_records_impl(project_root=root)
    record = next((item for item in records if item.tiering_id == tiering_id_text), None)
    if record is None:
        raise KeyError(f"未找到冷热分层记录：{tiering_id}")

    source_dir = Path(record.archive_dir)
    restore_id = f"ops_restore_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    restore_dir = _hub._ops_center_dir(root) / "restored_layers" / restore_id
    restore_dir.mkdir(parents=True, exist_ok=True)

    restored_file_total = 0
    if source_dir.is_dir():
        for file_path in source_dir.rglob("*"):
            if not file_path.is_file():
                continue
            target = restore_dir / file_path.relative_to(source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, target)
            restored_file_total += 1
    elif record.archive_zip_path and Path(record.archive_zip_path).is_file():
        with zipfile.ZipFile(record.archive_zip_path, "r") as zf:
            zf.extractall(restore_dir)
            restored_file_total = len([name for name in zf.namelist() if not name.endswith("/")])
    else:
        raise FileNotFoundError(f"归档目录或压缩包不存在：{record.archive_dir}")

    manifest_path = restore_dir / "restore_manifest.json"
    restore_record = OpsCenterStorageRestoreRecord(
        restore_id=restore_id,
        restored_at=_hub._now_text(),
        tiering_id=tiering_id_text,
        restore_dir=str(restore_dir),
        restored_file_total=restored_file_total,
        source_archive_dir=record.archive_dir,
        manifest_path=str(manifest_path),
        notes=[
            "本次采用分层恢复：归档内容恢复到 restored_layers，不直接覆盖在线热层。",
            "如需手动回查，可以从恢复层中选择单个文件回放到目标页面。",
        ],
    )
    _hub._write_json(manifest_path, asdict(restore_record))
    rows = _hub._read_list_payload(_hub._ops_storage_restore_path(root), "records")
    rows.insert(0, asdict(restore_record))
    _hub._write_list_payload(_hub._ops_storage_restore_path(root), "records", rows[:80])

    manifest = _hub._read_json(_hub._ops_storage_active_manifest_path(root), {})
    manifest = manifest if isinstance(manifest, dict) else {}
    raw_layers = manifest.get("active_layers")
    active_layers = [item for item in raw_layers if isinstance(item, dict)] if isinstance(raw_layers, list) else []
    active_layers.insert(
        0,
        {
            "tiering_id": tiering_id_text,
            "restore_id": restore_id,
            "archive_dir": record.archive_dir,
            "restore_dir": str(restore_dir),
            "activated_at": _hub._now_text(),
            "layer_type": "restored_layer",
        },
    )
    manifest["updated_at"] = _hub._now_text()
    manifest["active_layers"] = active_layers[:20]
    _hub._write_json(_hub._ops_storage_active_manifest_path(root), manifest)
    return restore_record


def _list_ops_center_storage_restore_records_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterStorageRestoreRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_storage_restore_path(project_root),
        "records",
        OpsCenterStorageRestoreRecord,
    )
    records = sorted(records, key=lambda item: str(item.restored_at or ""), reverse=True)
    normalized_limit = _optional_positive_int(limit)
    return records[:normalized_limit] if normalized_limit else records


def _record_ops_ledger_slow_query_impl(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    filters: dict[str, Any] | None = None,
    duration_ms: float = 0.0,
    result_count: int = 0,
    threshold_ms: float = 0.0,
) -> OpsLedgerSlowQueryRecord:
    root = _hub._get_project_root(project_root)
    duration_value = max(_finite_float(duration_ms, 0.0), 0.0)
    threshold_value = max(_finite_float(threshold_ms, 0.0), 0.0)
    result_count_value = _non_negative_int(result_count, 0)
    record = OpsLedgerSlowQueryRecord(
        query_id=f"ops_ledger_slow_query_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        created_at=_hub._now_text(),
        query=str(query or ""),
        filters=_safe_filters(filters),
        duration_ms=round(duration_value, 2),
        result_count=result_count_value,
        threshold_ms=round(threshold_value, 2),
        summary=f"查询耗时 {duration_value:.2f} ms，结果 {result_count_value} 条。",
    )
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "ledger_slow_queries")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "ledger_slow_queries", rows[:300])
    return record


def _list_ops_ledger_index_repairs_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerIndexRepairRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "ledger_index_repairs",
        OpsLedgerIndexRepairRecord,
    )
    records = sorted(records, key=lambda item: str(item.created_at or ""), reverse=True)
    normalized_limit = _optional_positive_int(limit)
    return records[:normalized_limit] if normalized_limit else records
