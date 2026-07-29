"""Search and template implementations for ops governance ledger."""

from __future__ import annotations

# SQL predicates are fixed strings assembled in this module; all search values are
# bound separately through SQLite parameters.
# ruff: noqa: S608

import json
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsGlobalSearchResult,
    OpsGovernanceSearchExport,
    OpsSearchTemplateRecord,
)
from yolov8.governance.ops_governance_ledger_shared import _hub, _ops_search_text_variants
from yolov8.governance.ops_governance_ledger_sync import _sync_ops_center_sqlite_ledger_impl


def _search_ops_center_ledger_impl(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    modules: list[str] | tuple[str, ...] | None = None,
    status: str = "",
    site: str = "",
    camera: str = "",
    risk_level: str = "",
    start_at: str = "",
    end_at: str = "",
    limit: int = 80,
    offset: int = 0,
    rebuild_if_missing: bool = True,
    slow_query_threshold_ms: float = 300.0,
) -> list[OpsGlobalSearchResult]:
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    if rebuild_if_missing and not db_path.exists():
        _sync_ops_center_sqlite_ledger_impl(project_root=root)
    if not db_path.exists():
        return []
    query_text = str(query or "").strip()
    module_values: list[str] = []
    for item in list(modules or []):
        module_values.extend(_ops_search_text_variants(str(item)))
    module_values = list(dict.fromkeys(module_values))
    where_parts: list[str] = []
    params: list[Any] = []
    if query_text:
        like = f"%{query_text}%"
        where_parts.append("(title LIKE ? OR summary LIKE ? OR payload_json LIKE ? OR record_id LIKE ?)")
        params.extend([like, like, like, like])
    if module_values:
        placeholders = ",".join("?" for _ in module_values)
        where_parts.append(f"module IN ({placeholders})")
        params.extend(module_values)
    status_values = _ops_search_text_variants(str(status or ""))
    if status_values:
        or_parts: list[str] = []
        for item in status_values:
            like = f"%{item}%"
            or_parts.append("(status LIKE ? OR payload_json LIKE ?)")
            params.extend([like, like])
        where_parts.append("(" + " OR ".join(or_parts) + ")")
    status_text = str(status or "").strip()
    for value, keys in (
        (site, ("site_id", "site_name", "project_root")),
        (camera, ("camera_id", "camera_label", "camera")),
        (risk_level, ("risk_level", "severity", "risk", "status")),
    ):
        text_values = _ops_search_text_variants(str(value or ""))
        if not text_values:
            continue
        key_terms = [f'"{key}"' for key in keys]
        or_parts: list[str] = []
        for text in text_values:
            like = f"%{text}%"
            or_parts.extend(["payload_json LIKE ?"] * (len(key_terms) + 1))
            params.extend([f"%{term}%{text}%" for term in key_terms])
            params.append(like)
            or_parts.extend(["title LIKE ?", "summary LIKE ?", "status LIKE ?"])
            params.extend([like, like, like])
        where_parts.append("(" + " OR ".join(or_parts) + ")")
    if str(start_at or "").strip():
        where_parts.append("occurred_at >= ?")
        params.append(str(start_at).strip())
    if str(end_at or "").strip():
        where_parts.append("occurred_at <= ?")
        params.append(str(end_at).strip())
    where_sql = "WHERE " + " AND ".join(where_parts) if where_parts else ""
    sql = (
        "SELECT id, module, title, summary, status, occurred_at, reference_path, target_page, payload_json "
        f"FROM ops_records {where_sql} ORDER BY occurred_at DESC, indexed_at DESC LIMIT ? OFFSET ?"
    )
    params.extend([max(int(limit), 1), max(int(offset), 0)])
    results: list[OpsGlobalSearchResult] = []
    query_started = time.perf_counter()
    with sqlite3.connect(db_path) as conn:
        _hub._ensure_ops_ledger_schema(conn)
        for row in conn.execute(sql, params).fetchall():
            result_id, module, title, summary, status_value, occurred_at, reference_path, target_page, payload_json = row
            text = f"{title}\n{summary}\n{payload_json}"
            score = 1.0
            if query_text:
                lower_query = query_text.lower()
                score = 5.0 if lower_query in str(title).lower() else (3.0 if lower_query in str(summary).lower() else 1.0)
            matched = ""
            if query_text:
                index = text.lower().find(query_text.lower())
                if index >= 0:
                    matched = text[max(0, index - 40): index + len(query_text) + 80].replace("\n", " ")
            if not matched:
                matched = str(summary or title or "")[:160]
            results.append(
                OpsGlobalSearchResult(
                    result_id=str(result_id),
                    module=str(module),
                    title=str(title),
                    summary=str(summary or ""),
                    matched_text=matched,
                    occurred_at=str(occurred_at or ""),
                    status=str(status_value or ""),
                    reference_path=str(reference_path or ""),
                    target_page=str(target_page or ""),
                    score=float(score),
                    tags=[str(module), str(status_value or "")],
                )
            )
    duration_ms = (time.perf_counter() - query_started) * 1000
    if duration_ms >= float(slow_query_threshold_ms or 0):
        _hub.record_ops_ledger_slow_query(
            project_root=root,
            query=query_text,
            filters={
                "modules": module_values,
                "status": status_text,
                "site": str(site or "").strip(),
                "camera": str(camera or "").strip(),
                "risk_level": str(risk_level or "").strip(),
                "start_at": str(start_at or "").strip(),
                "end_at": str(end_at or "").strip(),
                "limit": max(int(limit), 1),
                "offset": max(int(offset), 0),
            },
            duration_ms=duration_ms,
            result_count=len(results),
            threshold_ms=float(slow_query_threshold_ms or 0),
        )
    return sorted(results, key=lambda item: (item.score, item.occurred_at), reverse=True)


def _export_ops_center_search_results_impl(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    modules: list[str] | tuple[str, ...] | None = None,
    status: str = "",
    site: str = "",
    camera: str = "",
    risk_level: str = "",
    start_at: str = "",
    end_at: str = "",
    results: list[OpsGlobalSearchResult] | None = None,
) -> OpsGovernanceSearchExport:
    root = _hub._get_project_root(project_root)
    filters = {
        "modules": list(modules or []),
        "status": str(status or "").strip(),
        "site": str(site or "").strip(),
        "camera": str(camera or "").strip(),
        "risk_level": str(risk_level or "").strip(),
        "start_at": str(start_at or "").strip(),
        "end_at": str(end_at or "").strip(),
    }
    rows = list(results) if results is not None else _search_ops_center_ledger_impl(
        query,
        project_root=root,
        modules=modules,
        status=status,
        site=site,
        camera=camera,
        risk_level=risk_level,
        start_at=start_at,
        end_at=end_at,
        limit=500,
    )
    export_id = f"ops_search_export_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    export_dir = _hub._ops_center_dir(root) / "governance" / "search_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_path = export_dir / f"{export_id}.csv"
    markdown_path = export_dir / f"{export_id}.md"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _hub.csv.writer(handle)
        writer.writerow(["模块", "标题", "状态", "时间", "命中片段", "入口", "引用"])
        for item in rows:
            writer.writerow(
                [
                    item.module,
                    item.title,
                    item.status,
                    item.occurred_at,
                    item.matched_text,
                    item.target_page,
                    item.reference_path,
                ]
            )
    lines = [
        "# 全局运维搜索导出",
        "",
        f"- 导出时间：{_hub._now_text()}",
        f"- 关键字：{query or '-'}",
        f"- 结果数量：{len(rows)}",
        f"- 筛选条件：{json.dumps(filters, ensure_ascii=False)}",
        "",
        "## 结果",
    ]
    lines.extend(
        [
            f"- {item.module} | {item.title} | 状态：{item.status or '-'} | 时间：{item.occurred_at or '-'} | 入口：{item.target_page or '-'}"
            for item in rows
        ]
        or ["- 暂无搜索结果。"]
    )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsGovernanceSearchExport(
        export_id=export_id,
        created_at=_hub._now_text(),
        query=str(query or "").strip(),
        filters=filters,
        result_count=len(rows),
        csv_path=str(csv_path),
        markdown_path=str(markdown_path),
    )
    index_rows = _hub._read_list_payload(_hub._ops_governance_path(root), "search_exports")
    index_rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "search_exports", index_rows[:120])
    return record


def _apply_ops_search_template_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    limit: int = 80,
) -> tuple[OpsSearchTemplateRecord, list[OpsGlobalSearchResult]]:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "search_templates")
    target_index = -1
    payload: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        if isinstance(row, dict) and str(row.get("template_id", "")) == str(template_id):
            target_index = index
            payload = dict(row)
            break
    if payload is None:
        raise KeyError(f"未找到搜索模板：{template_id}")
    template = OpsSearchTemplateRecord(**payload)
    filters = dict(template.filters or {})
    results = _search_ops_center_ledger_impl(
        template.query,
        project_root=root,
        modules=filters.get("modules") or None,
        status=str(filters.get("status", "") or ""),
        site=str(filters.get("site", "") or ""),
        camera=str(filters.get("camera", "") or ""),
        risk_level=str(filters.get("risk_level", "") or ""),
        start_at=str(filters.get("start_at", "") or ""),
        end_at=str(filters.get("end_at", "") or ""),
        limit=limit,
    )
    template.use_count += 1
    template.last_used_at = _hub._now_text()
    template.updated_at = template.last_used_at
    rows[target_index] = asdict(template)
    _hub._write_list_payload(_hub._ops_governance_path(root), "search_templates", rows[:120])
    return template, results


def _delete_ops_search_template_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "search_templates")
    before = len(rows)
    rows = [
        row
        for row in rows
        if not isinstance(row, dict) or str(row.get("template_id", "")) != str(template_id)
    ]
    _hub._write_list_payload(_hub._ops_governance_path(root), "search_templates", rows[:120])
    return len(rows) != before


def _list_ops_governance_search_exports_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSearchExport]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "search_exports", OpsGovernanceSearchExport)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _save_ops_search_template_impl(
    name: str,
    *,
    project_root: str | Path | None = None,
    query: str = "",
    filters: dict | None = None,
    template_id: str = "",
    enabled: bool = True,
    note: str = "",
    group_name: str = "默认分组",
    site_group: str = "全部站点",
    risk_level: str = "全部风险",
    scenario: str = "通用场景",
    shared: bool = False,
    tags: list[str] | None = None,
) -> OpsSearchTemplateRecord:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "search_templates")
    now_text = _hub._now_text()
    resolved_id = str(template_id or "").strip()
    target_index = -1
    existing: dict[str, Any] = {}
    if resolved_id:
        for index, row in enumerate(rows):
            if isinstance(row, dict) and str(row.get("template_id", "")) == resolved_id:
                target_index = index
                existing = dict(row)
                break
    if not resolved_id:
        resolved_id = f"ops_search_template_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    record = OpsSearchTemplateRecord(
        template_id=resolved_id,
        name=str(name or "").strip() or "未命名搜索模板",
        created_at=str(existing.get("created_at") or now_text),
        updated_at=now_text,
        query=str(query or "").strip(),
        filters=dict(filters or {}),
        enabled=bool(enabled),
        use_count=int(existing.get("use_count", 0) or 0),
        last_used_at=str(existing.get("last_used_at", "") or ""),
        note=str(note or "").strip(),
        group_name=str(group_name or existing.get("group_name") or "默认分组").strip(),
        site_group=str(site_group or existing.get("site_group") or "全部站点").strip(),
        risk_level=str(risk_level or existing.get("risk_level") or "全部风险").strip(),
        scenario=str(scenario or existing.get("scenario") or "通用场景").strip(),
        shared=bool(shared if shared is not None else existing.get("shared", False)),
        tags=[str(item).strip() for item in list(tags or existing.get("tags") or []) if str(item).strip()],
    )
    if target_index >= 0:
        rows[target_index] = asdict(record)
    else:
        rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "search_templates", rows[:120])
    return record


def _list_ops_search_templates_impl(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
    group_name: str = "",
    site_group: str = "",
    risk_level: str = "",
    scenario: str = "",
    shared_only: bool = False,
    limit: int | None = None,
) -> list[OpsSearchTemplateRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "search_templates", OpsSearchTemplateRecord)
    if enabled_only:
        records = [item for item in records if item.enabled]
    if shared_only:
        records = [item for item in records if item.shared]
    for attr, value in (
        ("group_name", group_name),
        ("site_group", site_group),
        ("risk_level", risk_level),
        ("scenario", scenario),
    ):
        text = str(value or "").strip()
        if text and text not in {"全部", "all"}:
            records = [item for item in records if str(getattr(item, attr, "") or "") == text]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "_search_ops_center_ledger_impl",
    "_export_ops_center_search_results_impl",
    "_apply_ops_search_template_impl",
    "_delete_ops_search_template_impl",
    "_list_ops_governance_search_exports_impl",
    "_save_ops_search_template_impl",
    "_list_ops_search_templates_impl",
]
