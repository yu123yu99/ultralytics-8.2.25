"""Ops center SQLite ledger helper implementations."""

from __future__ import annotations

import yolov8.utils.ops_feature_hub_compat as _compat

__all__ = [
    "_ops_ledger_record_id",
    "_ops_ledger_time",
    "_ops_ledger_title",
    "_ops_ledger_summary",
    "_ops_ledger_reference",
    "_iter_ops_center_json_records",
    "_ensure_ops_ledger_schema",
    "_upsert_ops_ledger_records",
    "_ops_ledger_snapshot_report",
    "_record_ops_ledger_sync_metric",
]

_COMPAT_NAMES = (
    "Any",
    "OpsLedgerSQLiteSnapshot",
    "OpsLedgerSyncMetric",
    "Path",
    "_format_bytes",
    "_ops_center_dir",
    "_ops_governance_path",
    "_ops_ledger_db_path",
    "_ops_ledger_module_label",
    "_ops_ledger_target_page",
    "_now_text",
    "_read_json",
    "_read_list_payload",
    "_sha1_text",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "datetime",
    "json",
    "sqlite3",
)

for _name in _COMPAT_NAMES:
    if hasattr(_compat, _name):
        globals()[_name] = getattr(_compat, _name)

_OPS_LEDGER_MODULE_LABELS = {
    "model_release_history": "模型发布",
    "dataset_version_snapshots": "数据集版本",
    "alert_ticket_center": "告警工单",
    "camera_inference_policies": "摄像头策略",
    "multi_site_registry": "多站点注册表",
    "multi_site_health_snapshots": "多站点健康",
    "ops_message_inbox": "运维消息",
    "ops_policy_orchestration": "策略编排",
    "offline_diagnostic_packages": "离线诊断包",
    "protected_diagnostic_packages": "加密诊断包",
    "ops_center_storage_tiering": "冷热分层",
    "field_acceptance_score_reports": "验收评分",
    "multi_site_effect_comparisons": "效果对比",
}

_OPS_LEDGER_TARGET_PAGES = {
    "模型发布": "model_library",
    "数据集版本": "dataset",
    "告警工单": "ops_closed_loop",
    "摄像头策略": "multicam",
    "多站点注册表": "multi_site_registry",
    "多站点健康": "multi_site_health",
    "运维消息": "ops_inbox",
    "策略编排": "ops_policy_orchestration",
    "离线诊断包": "ops_closed_loop",
    "加密诊断包": "ops_closed_loop",
    "冷热分层": "ops_closed_loop",
    "验收评分": "field_acceptance_score",
    "效果对比": "multi_site_effect_compare",
}


def _ops_ledger_record_id(payload: dict[str, Any], fallback: str) -> str:
    for key in (
        "id",
        "record_id",
        "release_id",
        "snapshot_id",
        "ticket_id",
        "camera_id",
        "site_id",
        "message_id",
        "report_id",
        "package_id",
        "task_id",
        "rule_id",
        "schedule_id",
        "check_id",
        "event_id",
        "analysis_id",
        "backup_id",
        "sync_id",
    ):
        value = str(payload.get(key, "") or "").strip()
        if value:
            return value
    return fallback


def _ops_ledger_time(payload: dict[str, Any]) -> str:
    for key in (
        "updated_at",
        "generated_at",
        "created_at",
        "checked_at",
        "recorded_at",
        "released_at",
        "executed_at",
        "imported_at",
        "detected_at",
        "restored_at",
    ):
        value = str(payload.get(key, "") or "").strip()
        if value:
            return value
    return ""


def _ops_ledger_title(payload: dict[str, Any], record_id: str, module: str) -> str:
    for key in (
        "title",
        "name",
        "summary",
        "site_name",
        "camera_label",
        "rule_name",
        "model_path",
        "dataset_name",
        "template_name",
        "category",
    ):
        value = str(payload.get(key, "") or "").strip()
        if value:
            return value[:120]
    return f"{module} / {record_id}"


def _ops_ledger_summary(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("summary", "note", "verdict", "status", "risk_level", "severity", "suggestion"):
        value = payload.get(key)
        if isinstance(value, list):
            value = "；".join(str(item) for item in value[:3])
        text = str(value or "").strip()
        if text and text not in parts:
            parts.append(text)
    if not parts:
        compact = json.dumps(payload, ensure_ascii=False, default=str)
        return compact[:240]
    return "；".join(parts)[:240]


def _ops_ledger_reference(payload: dict[str, Any], source_file: Path) -> str:
    for key in (
        "markdown_path",
        "report_path",
        "reference_path",
        "json_path",
        "html_path",
        "pdf_path",
        "zip_path",
        "protected_path",
        "backup_dir",
        "project_root",
        "model_path",
        "dataset_path",
    ):
        value = str(payload.get(key, "") or "").strip()
        if value:
            return value
    return str(source_file)


def _iter_ops_center_json_records(root: Path) -> tuple[list[dict[str, Any]], int, int]:
    ops_root = _ops_center_dir(root)
    rows: list[dict[str, Any]] = []
    file_count = 0
    total_bytes = 0
    if not ops_root.exists():
        return rows, file_count, total_bytes
    for path in ops_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        try:
            relative = path.relative_to(ops_root)
        except ValueError:
            continue
        if relative.parts and relative.parts[0] in {"archive", "restored_layers"}:
            continue
        file_count += 1
        total_bytes += int(path.stat().st_size or 0)
        if path.suffix.lower() == ".jsonl":
            for index, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
                try:
                    payload = json.loads(line)
                except Exception:
                    continue
                if isinstance(payload, dict):
                    rows.append({"source_file": path, "key": "jsonl", "index": index, "payload": payload})
            continue
        payload = _read_json(path, {})
        if isinstance(payload, dict):
            emitted = False
            for key, value in payload.items():
                if not isinstance(value, list):
                    continue
                for index, item in enumerate(value):
                    if isinstance(item, dict):
                        rows.append({"source_file": path, "key": str(key), "index": index, "payload": item})
                        emitted = True
            if not emitted:
                rows.append({"source_file": path, "key": path.stem, "index": 0, "payload": payload})
        elif isinstance(payload, list):
            for index, item in enumerate(payload):
                if isinstance(item, dict):
                    rows.append({"source_file": path, "key": path.stem, "index": index, "payload": item})
    return rows, file_count, total_bytes


def _ensure_ops_ledger_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ops_records (
            id TEXT PRIMARY KEY,
            module TEXT NOT NULL,
            source_file TEXT NOT NULL,
            record_key TEXT NOT NULL,
            record_id TEXT NOT NULL,
            title TEXT NOT NULL,
            summary TEXT,
            status TEXT,
            occurred_at TEXT,
            reference_path TEXT,
            target_page TEXT,
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ops_records_module ON ops_records(module)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ops_records_time ON ops_records(occurred_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ops_records_status ON ops_records(status)")


def _upsert_ops_ledger_records(
    conn: sqlite3.Connection,
    raw_rows: list[dict[str, Any]],
    *,
    indexed_at: str,
) -> set[str]:
    modules: set[str] = set()
    for item in raw_rows:
        payload = dict(item["payload"])
        source_file = Path(item["source_file"])
        key = str(item["key"])
        module = _ops_ledger_module_label(source_file, key)
        modules.add(module)
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        payload_hash = _sha1_text(payload_json)
        record_id = _ops_ledger_record_id(payload, f"{source_file.stem}_{item['index']}")
        row_id = _sha1_text(f"{source_file}|{key}|{record_id}|{payload_hash}")
        title = _ops_ledger_title(payload, record_id, module)
        summary = _ops_ledger_summary(payload)
        status = str(payload.get("status", "") or payload.get("risk_level", "") or payload.get("severity", "") or "")
        occurred_at = _ops_ledger_time(payload)
        reference_path = _ops_ledger_reference(payload, source_file)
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
                str(source_file),
                key,
                record_id,
                title,
                summary,
                status,
                occurred_at,
                reference_path,
                _ops_ledger_target_page(module),
                payload_json,
                payload_hash,
                indexed_at,
            ),
        )
    return modules


def _ops_ledger_snapshot_report(
    *,
    root: Path,
    snapshot_id: str,
    indexed_at: str,
    db_path: Path,
    modules: set[str],
    record_count: int,
    file_count: int,
    total_bytes: int,
    suggestions: list[str],
    title: str = "ops_center SQLite 台账同步报告",
) -> OpsLedgerSQLiteSnapshot:
    report_dir = _ops_center_dir(root) / "ledger_sqlite"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{snapshot_id}.md"
    json_path = report_dir / f"{snapshot_id}.json"
    lines = [
        f"# {title}",
        "",
        f"- 同步时间：{indexed_at}",
        f"- SQLite 路径：{db_path}",
        f"- 扫描文件：{file_count} 个",
        f"- 索引记录：{record_count} 条",
        f"- 模块数量：{len(modules)} 个",
        f"- 原始体积：{_format_bytes(total_bytes)}",
        "",
        "## 模块",
        *(([f"- {item}" for item in sorted(modules)] or ["- 暂无模块。"])),
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    snapshot = OpsLedgerSQLiteSnapshot(
        snapshot_id=snapshot_id,
        generated_at=indexed_at,
        db_path=str(db_path),
        indexed_modules=len(modules),
        record_count=record_count,
        file_count=file_count,
        total_bytes=total_bytes,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        suggestions=suggestions,
    )
    _write_json(json_path, asdict(snapshot))
    rows = _read_list_payload(_ops_governance_path(root), "ledger_snapshots")
    rows.insert(0, asdict(snapshot))
    _write_list_payload(_ops_governance_path(root), "ledger_snapshots", rows[:120])
    return snapshot


def _record_ops_ledger_sync_metric(
    *,
    root: Path,
    started_at: str,
    mode: str,
    reason: str,
    duration_ms: float,
    changed_file_count: int,
    scanned_file_count: int,
    snapshot: OpsLedgerSQLiteSnapshot | None,
    status: str,
    error: str = "",
) -> OpsLedgerSyncMetric:
    metric_id = f"ops_ledger_metric_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    db_path = _ops_ledger_db_path(root)
    db_size = db_path.stat().st_size if db_path.exists() else 0
    record = OpsLedgerSyncMetric(
        metric_id=metric_id,
        started_at=started_at,
        finished_at=_now_text(),
        mode=mode,
        reason=reason,
        duration_ms=round(float(duration_ms), 2),
        changed_file_count=max(int(changed_file_count or 0), 0),
        scanned_file_count=max(int(scanned_file_count or 0), 0),
        record_count=int(snapshot.record_count) if snapshot else 0,
        indexed_modules=int(snapshot.indexed_modules) if snapshot else 0,
        db_size_bytes=int(db_size or 0),
        status=status,
        error=error,
        snapshot_id=snapshot.snapshot_id if snapshot else "",
        markdown_path=snapshot.markdown_path if snapshot else "",
        json_path=snapshot.json_path if snapshot else "",
    )
    rows = _read_list_payload(_ops_governance_path(root), "ledger_sync_metrics")
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "ledger_sync_metrics", rows[:300])
    return record


