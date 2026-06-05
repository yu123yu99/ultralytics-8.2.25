"""SQLite sync implementations for ops governance ledger."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from yolov8.utils.ops_feature_hub_records import (
    OpsLedgerAutoSyncState,
    OpsLedgerSQLiteSnapshot,
    OpsLedgerSlowQueryRecord,
    OpsLedgerSyncMetric,
)
from yolov8.governance.ops_governance_ledger_shared import _hub


def _sync_ops_center_sqlite_ledger_impl(
    *,
    project_root: str | Path | None = None,
    rebuild: bool = True,
) -> OpsLedgerSQLiteSnapshot:
    started_at = _hub._now_text()
    started_perf = _hub.time.perf_counter()
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw_rows, file_count, total_bytes = _hub._iter_ops_center_json_records(root)
        indexed_at = _hub._now_text()
        snapshot_id = f"ops_ledger_sqlite_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        with _hub.sqlite3.connect(db_path) as conn:
            _hub._ensure_ops_ledger_schema(conn)
            if rebuild:
                conn.execute("DELETE FROM ops_records")
            modules = _hub._upsert_ops_ledger_records(conn, raw_rows, indexed_at=indexed_at)
            conn.commit()
            record_count = int(conn.execute("SELECT COUNT(*) FROM ops_records").fetchone()[0])
        suggestions = [
            "SQLite 当前作为镜像索引使用，原 JSON 台账仍是主写入来源。",
            "如果后续数据规模继续增长，可以按模块逐步把高频查询迁到 SQLite。",
        ]
        snapshot = _hub._ops_ledger_snapshot_report(
            root=root,
            snapshot_id=snapshot_id,
            indexed_at=indexed_at,
            db_path=db_path,
            modules=modules,
            record_count=record_count,
            file_count=file_count,
            total_bytes=total_bytes,
            suggestions=suggestions,
        )
        _hub._record_ops_ledger_sync_metric(
            root=root,
            started_at=started_at,
            mode="全量",
            reason="手动全量同步" if rebuild else "追加同步",
            duration_ms=(_hub.time.perf_counter() - started_perf) * 1000,
            changed_file_count=file_count,
            scanned_file_count=file_count,
            snapshot=snapshot,
            status="成功",
        )
        return snapshot
    except Exception as exc:
        _hub._record_ops_ledger_sync_metric(
            root=root,
            started_at=started_at,
            mode="全量",
            reason="手动全量同步" if rebuild else "追加同步",
            duration_ms=(_hub.time.perf_counter() - started_perf) * 1000,
            changed_file_count=0,
            scanned_file_count=0,
            snapshot=None,
            status="失败",
            error=str(exc),
        )
        raise


def _list_ops_ledger_sync_metrics_impl(
    *,
    project_root: str | Path | None = None,
    status: str = "",
    limit: int | None = None,
) -> list[OpsLedgerSyncMetric]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "ledger_sync_metrics", OpsLedgerSyncMetric)
    status_text = str(status or "").strip()
    if status_text and status_text not in {"全部", "all"}:
        records = [item for item in records if item.status == status_text]
    records = sorted(records, key=lambda item: item.finished_at, reverse=True)
    return records[:limit] if limit else records


def _list_ops_ledger_slow_queries_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerSlowQueryRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "ledger_slow_queries", OpsLedgerSlowQueryRecord)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _list_ops_center_sqlite_ledger_snapshots_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerSQLiteSnapshot]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "ledger_snapshots",
        OpsLedgerSQLiteSnapshot,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _get_ops_ledger_auto_sync_state_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerAutoSyncState:
    payload = _hub._read_json(_hub._ops_governance_path(project_root), {})
    state = payload.get("ledger_auto_sync", {}) if isinstance(payload, dict) else {}
    if not isinstance(state, dict):
        state = {}
    try:
        return OpsLedgerAutoSyncState(**state)
    except TypeError:
        allowed = OpsLedgerAutoSyncState.__dataclass_fields__
        return OpsLedgerAutoSyncState(**{key: value for key, value in state.items() if key in allowed})


def _set_ops_ledger_auto_sync_state_impl(
    *,
    project_root: str | Path | None = None,
    enabled: bool | None = None,
    interval_minutes: int | None = None,
    pending_reason: str | None = None,
    last_status: str | None = None,
    last_error: str | None = None,
) -> OpsLedgerAutoSyncState:
    root = _hub._get_project_root(project_root)
    payload = _hub._read_json(_hub._ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    current = asdict(_get_ops_ledger_auto_sync_state_impl(project_root=root))
    if enabled is not None:
        current["enabled"] = bool(enabled)
    if interval_minutes is not None:
        current["interval_minutes"] = max(1, int(interval_minutes))
    if pending_reason is not None:
        current["pending_reason"] = str(pending_reason)
    if last_status is not None:
        current["last_status"] = str(last_status)
    if last_error is not None:
        current["last_error"] = str(last_error)
    current["updated_at"] = _hub._now_text()
    payload["ledger_auto_sync"] = current
    payload["updated_at"] = _hub._now_text()
    _hub._write_json(_hub._ops_governance_path(root), payload)
    return OpsLedgerAutoSyncState(**current)


def _update_ops_ledger_auto_sync_after_snapshot_impl(
    root: Path,
    snapshot: OpsLedgerSQLiteSnapshot,
    *,
    status: str,
    error: str = "",
) -> OpsLedgerAutoSyncState:
    payload = _hub._read_json(_hub._ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    current = asdict(_get_ops_ledger_auto_sync_state_impl(project_root=root))
    current.update(
        {
            "last_sync_at": snapshot.generated_at,
            "last_snapshot_id": snapshot.snapshot_id,
            "last_record_count": int(snapshot.record_count),
            "last_status": status,
            "last_error": error,
            "pending_reason": "",
            "updated_at": _hub._now_text(),
        }
    )
    payload["ledger_auto_sync"] = current
    payload["updated_at"] = _hub._now_text()
    _hub._write_json(_hub._ops_governance_path(root), payload)
    return OpsLedgerAutoSyncState(**current)


def _run_ops_ledger_incremental_sync_impl(
    *,
    project_root: str | Path | None = None,
    reason: str = "手动触发",
    force: bool = False,
) -> OpsLedgerSQLiteSnapshot:
    started_at = _hub._now_text()
    started_perf = _hub.time.perf_counter()
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        state = _get_ops_ledger_auto_sync_state_impl(project_root=root)
        if force or not db_path.exists() or not state.last_sync_at:
            snapshot = _sync_ops_center_sqlite_ledger_impl(project_root=root, rebuild=True)
            _update_ops_ledger_auto_sync_after_snapshot_impl(root, snapshot, status=f"{reason}：已完成全量基线同步")
            return snapshot

        threshold = _hub._parse_time(state.last_sync_at)
        raw_rows, file_count, total_bytes = _hub._iter_ops_center_json_records(root)
        changed_files: set[Path] = set()
        if threshold is None:
            changed_files = {Path(item["source_file"]) for item in raw_rows}
        else:
            threshold_ts = threshold.timestamp() - 1.0
            for item in raw_rows:
                source_file = Path(item["source_file"])
                try:
                    if source_file.stat().st_mtime >= threshold_ts:
                        changed_files.add(source_file)
                except OSError:
                    continue
        changed_rows = [item for item in raw_rows if Path(item["source_file"]) in changed_files]
        indexed_at = _hub._now_text()
        snapshot_id = f"ops_ledger_incremental_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        suggestions = [
            "本次采用增量同步，只刷新发生变化的源台账文件。",
            "如果搜索结果疑似不一致，可在运维治理中心手动执行一次全量 SQLite 台账同步。",
        ]
        with sqlite3.connect(db_path) as conn:
            _hub._ensure_ops_ledger_schema(conn)
            modules: set[str] = set()
            if changed_files:
                conn.executemany(
                    "DELETE FROM ops_records WHERE source_file = ?",
                    [(str(path),) for path in sorted(changed_files, key=str)],
                )
                modules = _hub._upsert_ops_ledger_records(conn, changed_rows, indexed_at=indexed_at)
            record_count = int(conn.execute("SELECT COUNT(*) FROM ops_records").fetchone()[0])
            if not modules:
                modules = {str(row[0]) for row in conn.execute("SELECT DISTINCT module FROM ops_records").fetchall()}
            conn.commit()
        changed_bytes = sum((path.stat().st_size if path.exists() else 0) for path in changed_files)
        snapshot = _hub._ops_ledger_snapshot_report(
            root=root,
            snapshot_id=snapshot_id,
            indexed_at=indexed_at,
            db_path=db_path,
            modules=modules,
            record_count=record_count,
            file_count=len(changed_files) if changed_files else file_count,
            total_bytes=int(changed_bytes if changed_files else total_bytes),
            suggestions=suggestions,
            title="ops_center SQLite 台账增量同步报告",
        )
        status = f"{reason}：增量同步 {len(changed_files)} 个文件"
        _update_ops_ledger_auto_sync_after_snapshot_impl(root, snapshot, status=status)
        _hub._record_ops_ledger_sync_metric(
            root=root,
            started_at=started_at,
            mode="增量",
            reason=reason,
            duration_ms=(_hub.time.perf_counter() - started_perf) * 1000,
            changed_file_count=len(changed_files),
            scanned_file_count=file_count,
            snapshot=snapshot,
            status="成功",
        )
        return snapshot
    except Exception as exc:
        _hub._record_ops_ledger_sync_metric(
            root=root,
            started_at=started_at,
            mode="增量",
            reason=reason,
            duration_ms=(_hub.time.perf_counter() - started_perf) * 1000,
            changed_file_count=0,
            scanned_file_count=0,
            snapshot=None,
            status="失败",
            error=str(exc),
        )
        raise


def _run_due_ops_ledger_auto_sync_impl(
    *,
    project_root: str | Path | None = None,
    reason: str = "定时任务",
) -> OpsLedgerAutoSyncState:
    root = _hub._get_project_root(project_root)
    state = _get_ops_ledger_auto_sync_state_impl(project_root=root)
    if not state.enabled:
        return state
    now_dt = datetime.now()
    last_dt = _hub._parse_time(state.last_sync_at)
    due_by_time = last_dt is None or (now_dt - last_dt) >= timedelta(minutes=max(1, int(state.interval_minutes or 5)))
    due_by_pending = bool(str(state.pending_reason or "").strip())
    if not due_by_time and not due_by_pending:
        return state
    try:
        _run_ops_ledger_incremental_sync_impl(project_root=root, reason=reason)
        return _get_ops_ledger_auto_sync_state_impl(project_root=root)
    except Exception as exc:
        return _set_ops_ledger_auto_sync_state_impl(
            project_root=root,
            last_status=f"{reason}：同步失败",
            last_error=str(exc),
        )


__all__ = [
    "_sync_ops_center_sqlite_ledger_impl",
    "_list_ops_ledger_sync_metrics_impl",
    "_list_ops_ledger_slow_queries_impl",
    "_list_ops_center_sqlite_ledger_snapshots_impl",
    "_get_ops_ledger_auto_sync_state_impl",
    "_set_ops_ledger_auto_sync_state_impl",
    "_update_ops_ledger_auto_sync_after_snapshot_impl",
    "_run_ops_ledger_incremental_sync_impl",
    "_run_due_ops_ledger_auto_sync_impl",
]
