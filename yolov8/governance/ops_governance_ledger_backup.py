"""Backup and restore implementations for ops governance ledger."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from yolov8.utils.ops_feature_hub_records import OpsLedgerModuleBackupRecord
from yolov8.governance.ops_governance_ledger_shared import _hub
from yolov8.governance.ops_governance_ledger_sync import _sync_ops_center_sqlite_ledger_impl


def _backup_ops_ledger_module_impl(
    module: str,
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerModuleBackupRecord:
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    if not db_path.exists():
        _sync_ops_center_sqlite_ledger_impl(project_root=root)
    module_text = str(module or "").strip() or "全部"
    backup_id = f"ops_ledger_backup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    backup_dir = _hub._ops_center_dir(root) / "ledger_sqlite" / "module_backups" / backup_id
    backup_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        _hub._ensure_ops_ledger_schema(conn)
        if module_text in {"全部", "all"}:
            rows = conn.execute("SELECT module, payload_json FROM ops_records ORDER BY occurred_at DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT module, payload_json FROM ops_records WHERE module = ? ORDER BY occurred_at DESC",
                (module_text,),
            ).fetchall()
    payload_rows = [{"module": row[0], "payload": json.loads(row[1])} for row in rows]
    manifest_path = backup_dir / "模块备份清单.json"
    payload_path = backup_dir / "模块台账.json"
    _hub._write_json(payload_path, {"module": module_text, "records": payload_rows})
    record = OpsLedgerModuleBackupRecord(
        backup_id=backup_id,
        created_at=_hub._now_text(),
        module=module_text,
        mode="备份",
        record_count=len(payload_rows),
        manifest_path=str(manifest_path),
        summary=f"已备份 {module_text} 模块 {len(payload_rows)} 条 SQLite 索引记录。",
    )
    _hub._write_json(manifest_path, asdict(record))
    zip_path = backup_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in backup_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(backup_dir))
    record.backup_zip_path = str(zip_path)
    _hub._write_json(manifest_path, asdict(record))
    rows_index = _hub._read_list_payload(_hub._ops_governance_path(root), "ledger_module_backups")
    rows_index.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "ledger_module_backups", rows_index[:100])
    return record


def _restore_ops_ledger_module_backup_impl(
    backup_zip_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerModuleBackupRecord:
    root = _hub._get_project_root(project_root)
    source = Path(backup_zip_path)
    if not source.is_file():
        raise FileNotFoundError(f"模块备份不存在：{source}")
    restore_id = f"ops_ledger_restore_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    restore_dir = _hub._ops_center_dir(root) / "ledger_sqlite" / "module_restores" / restore_id
    restore_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source, "r") as zf:
        zf.extractall(restore_dir)
    payload = _hub._read_json(restore_dir / "模块台账.json", {})
    records = list(payload.get("records") or []) if isinstance(payload, dict) else []
    db_path = _hub._ops_ledger_db_path(root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        _hub._ensure_ops_ledger_schema(conn)
        for index, item in enumerate(records):
            if not isinstance(item, dict) or not isinstance(item.get("payload"), dict):
                continue
            module = str(item.get("module") or payload.get("module") or "恢复模块")
            row_payload = dict(item["payload"])
            payload_json = json.dumps(row_payload, ensure_ascii=False, sort_keys=True, default=str)
            payload_hash = _hub._sha1_text(payload_json)
            record_id = _hub._ops_ledger_record_id(row_payload, f"restore_{index}")
            row_id = _hub._sha1_text(f"restore|{module}|{record_id}|{payload_hash}")
            conn.execute(
                """
                INSERT OR REPLACE INTO ops_records
                (id, module, source_file, record_key, record_id, title, summary, status,
                 occurred_at, reference_path, target_page, payload_json, payload_hash, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id,
                    module,
                    str(source),
                    "restored",
                    record_id,
                    _hub._ops_ledger_title(row_payload, record_id, module),
                    _hub._ops_ledger_summary(row_payload),
                    str(row_payload.get("status", "") or ""),
                    _hub._ops_ledger_time(row_payload),
                    _hub._ops_ledger_reference(row_payload, source),
                    _hub._ops_ledger_target_page(module),
                    payload_json,
                    payload_hash,
                    _hub._now_text(),
                ),
            )
        conn.commit()
    record = OpsLedgerModuleBackupRecord(
        backup_id=restore_id,
        created_at=_hub._now_text(),
        module=str(payload.get("module") or "恢复模块") if isinstance(payload, dict) else "恢复模块",
        mode="恢复",
        record_count=len(records),
        backup_zip_path=str(source),
        manifest_path=str(restore_dir / "模块备份清单.json"),
        summary=f"已恢复 {len(records)} 条记录到 SQLite 镜像索引，未覆盖 JSON 主台账。",
    )
    rows_index = _hub._read_list_payload(_hub._ops_governance_path(root), "ledger_module_backups")
    rows_index.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "ledger_module_backups", rows_index[:100])
    return record


def _list_ops_ledger_module_backups_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerModuleBackupRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "ledger_module_backups",
        OpsLedgerModuleBackupRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "_backup_ops_ledger_module_impl",
    "_restore_ops_ledger_module_backup_impl",
    "_list_ops_ledger_module_backups_impl",
]
