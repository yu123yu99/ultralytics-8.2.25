"""Dashboard, report, and archive helpers for ops governance."""

from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsCenterCompressionRecord,
    OpsGovernanceDashboardSnapshot,
    OpsGovernanceReportBundle,
)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _build_ops_governance_dashboard_snapshot_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsGovernanceDashboardSnapshot:
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    record_count = 0
    module_count = 0
    if db_path.exists():
        with _hub.sqlite3.connect(db_path) as conn:
            _hub._ensure_ops_ledger_schema(conn)
            record_count = int(conn.execute("SELECT COUNT(*) FROM ops_records").fetchone()[0])
            module_count = int(conn.execute("SELECT COUNT(DISTINCT module) FROM ops_records").fetchone()[0])
    issues = _hub.detect_ops_quick_fix_issues(project_root=root)
    impacts = _hub.list_ops_config_impact_reports(project_root=root, limit=80)
    approvals = _hub.list_ops_config_change_approvals(project_root=root, limit=80)
    reviews = _hub.list_model_release_effect_review_v2_reports(project_root=root, limit=1)
    exports = _hub.list_ops_governance_search_exports(project_root=root, limit=50)
    hotword_counts: dict[str, int] = {}
    for item in exports:
        query = str(item.query or "").strip()
        if query:
            hotword_counts[query] = hotword_counts.get(query, 0) + 1
    for issue in issues[:20]:
        hotword_counts[issue.category] = hotword_counts.get(issue.category, 0) + 1
    search_hotwords = [item for item, _ in sorted(hotword_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]]
    latest_review = reviews[0] if reviews else None
    high_risk_change_count = sum(1 for item in impacts if item.risk_level == "高") + sum(
        1 for item in approvals if item.risk_level == "高" and item.status in {"待审批", "已批准"}
    )
    cards = [
        {"标题": "SQLite 记录数", "数值": record_count, "说明": f"覆盖 {module_count} 个模块"},
        {"标题": "待办问题", "数值": len(issues), "说明": f"高风险 {sum(1 for item in issues if item.severity == '高')} 个"},
        {"标题": "高风险变更", "数值": high_risk_change_count, "说明": "来自影响预估和待审批单"},
        {
            "标题": "最近复盘",
            "数值": latest_review.verdict if latest_review else "暂无",
            "说明": latest_review.keep_recommendation if latest_review else "尚未生成上线复盘",
        },
        {
            "标题": "搜索热词",
            "数值": "、".join(search_hotwords[:3]) if search_hotwords else "暂无",
            "说明": "来自搜索导出和问题分类",
        },
    ]
    suggestions: list[str] = []
    if not db_path.exists():
        suggestions.append("建议先启用 SQLite 台账自动增量同步，保证全局搜索可用。")
    if issues:
        suggestions.append("建议优先处理现场问题快速修复中心的高风险项。")
    if high_risk_change_count:
        suggestions.append("高风险配置变更建议走审批预演闭环并生成执行后复盘。")
    if not suggestions:
        suggestions.append("当前治理中心未发现明显待办，可继续保持自动同步和定期巡检。")
    snapshot = OpsGovernanceDashboardSnapshot(
        snapshot_id=f"ops_governance_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        generated_at=_hub._now_text(),
        sqlite_record_count=record_count,
        sqlite_module_count=module_count,
        pending_issue_count=len(issues),
        high_risk_change_count=high_risk_change_count,
        latest_review_verdict=latest_review.verdict if latest_review else "",
        latest_review_recommendation=latest_review.keep_recommendation if latest_review else "",
        search_hotwords=search_hotwords,
        cards=cards,
        suggestions=suggestions,
    )
    payload = _hub._read_json(_hub._ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    payload["latest_dashboard"] = asdict(snapshot)
    payload["updated_at"] = _hub._now_text()
    _hub._write_json(_hub._ops_governance_path(root), payload)
    return snapshot


def _export_ops_governance_report_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsGovernanceReportBundle:
    root = _hub._get_project_root(project_root)
    dashboard = _build_ops_governance_dashboard_snapshot_impl(project_root=root)
    state = _hub.get_ops_ledger_auto_sync_state(project_root=root)
    metrics = _hub.list_ops_ledger_sync_metrics(project_root=root, limit=10)
    slow_queries = _hub.list_ops_ledger_slow_queries(project_root=root, limit=10)
    issues = _hub.detect_ops_quick_fix_issues(project_root=root)
    approvals = _hub.query_ops_config_change_approvals(project_root=root, status="待审批")
    reviews = _hub.list_model_release_effect_review_v2_reports(project_root=root, limit=5)
    report_id = f"ops_governance_report_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    pdf_path = report_dir / f"{report_id}.pdf"
    json_path = report_dir / f"{report_id}.json"
    suggestions = list(dashboard.suggestions or [])
    if slow_queries:
        suggestions.append("存在慢查询记录，建议使用模块、时间、状态筛选或运行 SQLite 索引维护。")
    if metrics and metrics[0].status == "失败":
        suggestions.append("最近一次 SQLite 同步失败，建议进入同步可观测中心查看失败原因。")
    lines = [
        "# 运维治理中心总览报告",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- SQLite 记录：{dashboard.sqlite_record_count} 条，模块 {dashboard.sqlite_module_count} 个",
        f"- 待办问题：{dashboard.pending_issue_count} 个",
        f"- 高风险变更：{dashboard.high_risk_change_count} 个",
        f"- 最近复盘：{dashboard.latest_review_verdict or '暂无'}",
        f"- 自动同步：{'启用' if state.enabled else '停用'}，周期 {state.interval_minutes} 分钟，最近状态：{state.last_status}",
        "",
        "## 首页卡片",
    ]
    lines.extend([f"- {item.get('标题')}：{item.get('数值')}（{item.get('说明')}）" for item in dashboard.cards] or ["- 暂无卡片数据。"])
    lines.extend(["", "## SQLite 同步可观测"])
    lines.extend(
        [
            f"- {item.finished_at} | {item.mode} | {item.status} | {item.duration_ms:.1f} ms | 文件 {item.changed_file_count}/{item.scanned_file_count} | 记录 {item.record_count}"
            for item in metrics
        ]
        or ["- 暂无同步记录。"]
    )
    lines.extend(["", "## 慢查询"])
    lines.extend(
        [f"- {item.created_at} | {item.duration_ms:.1f} ms | {item.query or '-'} | {item.summary}" for item in slow_queries]
        or ["- 暂无慢查询记录。"]
    )
    lines.extend(["", "## 待办问题"])
    lines.extend([f"- [{item.severity}] {item.category} / {item.title}：{item.summary}" for item in issues[:20]] or ["- 暂无待办问题。"])
    lines.extend(["", "## 待审批变更"])
    lines.extend(
        [f"- {item.updated_at} | {item.change_type} | {item.target or '-'} | {item.risk_level} | {item.preview_summary}" for item in approvals[:20]]
        or ["- 暂无待审批变更。"]
    )
    lines.extend(["", "## 最近复盘"])
    lines.extend(
        [f"- {item.generated_at} | {Path(item.model_path or '-').name} | {item.verdict} | {item.keep_recommendation}" for item in reviews]
        or ["- 暂无复盘记录。"]
    )
    lines.extend(["", "## 建议", *[f"- {item}" for item in suggestions]])
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, "运维治理中心总览报告"), encoding="utf-8")
    _hub._write_pdf_report(pdf_path, "运维治理中心总览报告", [line for line in markdown_text.splitlines() if line.strip()])
    bundle = OpsGovernanceReportBundle(
        report_id=report_id,
        generated_at=_hub._now_text(),
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        summary=f"治理报告已生成：SQLite {dashboard.sqlite_record_count} 条，待办 {dashboard.pending_issue_count} 个。",
        suggestions=suggestions,
    )
    _hub._write_json(
        json_path,
        asdict(bundle)
        | {
            "dashboard": asdict(dashboard),
            "auto_sync_state": asdict(state),
            "sync_metrics": [asdict(item) for item in metrics],
            "slow_queries": [asdict(item) for item in slow_queries],
            "issues": [asdict(item) for item in issues[:50]],
            "approvals": [asdict(item) for item in approvals[:50]],
        },
    )
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "governance_reports")
    rows.insert(0, asdict(bundle))
    _hub._write_list_payload(_hub._ops_governance_path(root), "governance_reports", rows[:120])
    return bundle


def _list_ops_center_compression_records_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterCompressionRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "compression_records",
        OpsCenterCompressionRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _run_ops_center_monthly_compression_impl(
    *,
    project_root: str | Path | None = None,
    retention_days: int = 30,
    rebuild_sqlite: bool = True,
    vacuum: bool = True,
) -> OpsCenterCompressionRecord:
    root = _hub._get_project_root(project_root)
    ops_root = _hub._ops_center_dir(root)
    ops_root.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    cutoff = now - timedelta(days=max(int(retention_days or 30), 1))
    month_label = cutoff.strftime("%Y-%m")
    compression_id = f"ops_compress_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    archive_dir = ops_root / "archive" / "monthly" / month_label / compression_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived_file_count = 0
    archived_bytes = 0
    cold_index: list[dict[str, Any]] = []
    for path in ops_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(ops_root)
        except ValueError:
            continue
        if relative.parts and relative.parts[0] in {"archive", "restored_layers"}:
            continue
        if path.name in {
            _hub._OPS_LEDGER_DB_FILE,
            _hub._OPS_GOVERNANCE_FILE,
            _hub._OPS_STORAGE_ACTIVE_MANIFEST_FILE,
        }:
            continue
        try:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime)
        except OSError:
            continue
        if modified_at >= cutoff:
            continue
        target = archive_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        file_size = int(path.stat().st_size or 0)
        archived_file_count += 1
        archived_bytes += file_size
        cold_index.append(
            {
                "path": str(relative),
                "archive_path": str(target),
                "bytes": file_size,
                "modified_at": _hub._now_text(modified_at),
                "month": modified_at.strftime("%Y-%m"),
            }
        )
    cold_query_index_path = archive_dir / "冷数据查询索引.json"
    _hub._write_json(cold_query_index_path, {"created_at": _hub._now_text(now), "items": cold_index})
    archive_zip_path = ""
    if archived_file_count:
        zip_path = archive_dir.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in archive_dir.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(archive_dir))
        archive_zip_path = str(zip_path)
    db_path = _hub._ops_ledger_db_path(root)
    db_size_before = db_path.stat().st_size if db_path.exists() else 0
    if rebuild_sqlite:
        _hub.sync_ops_center_sqlite_ledger(project_root=root, rebuild=True)
    if vacuum and db_path.exists():
        with sqlite3.connect(db_path) as conn:
            conn.execute("VACUUM")
    db_size_after = db_path.stat().st_size if db_path.exists() else 0
    markdown_path = archive_dir / "长期运行数据压缩报告.md"
    json_path = archive_dir / "长期运行数据压缩报告.json"
    suggestions = [
        "归档当前采用复制方式，不删除在线热层文件；待确认稳定后再决定是否清理热层历史。",
        "SQLite 已按需要重建和压缩；若后续搜索仍偏慢，建议先查看慢查询记录。",
        "冷数据可通过冷归档查询入口按关键字或月份定位，再决定是否恢复到临时查看区。",
    ]
    summary = (
        f"已归档 {archived_file_count} 个冷数据文件，"
        f"SQLite { _hub._format_bytes(db_size_before) } -> { _hub._format_bytes(db_size_after) }。"
    )
    lines = [
        "# ops_center 长期运行数据压缩报告",
        "",
        f"- 执行时间：{_hub._now_text(now)}",
        f"- 归档月份：{month_label}",
        f"- 保留天数：{retention_days}",
        f"- 归档文件：{archived_file_count} 个，约 {_hub._format_bytes(archived_bytes)}",
        f"- SQLite 体积：{_hub._format_bytes(db_size_before)} -> {_hub._format_bytes(db_size_after)}",
        f"- 重建 SQLite：{'是' if rebuild_sqlite else '否'}",
        f"- 执行 VACUUM：{'是' if vacuum else '否'}",
        f"- 归档目录：{archive_dir}",
        f"- 压缩包：{archive_zip_path or '未生成'}",
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsCenterCompressionRecord(
        compression_id=compression_id,
        created_at=_hub._now_text(now),
        month_label=month_label,
        retention_days=int(retention_days),
        archived_file_count=archived_file_count,
        archived_bytes=archived_bytes,
        archive_dir=str(archive_dir),
        archive_zip_path=archive_zip_path,
        db_size_before=int(db_size_before or 0),
        db_size_after=int(db_size_after or 0),
        rebuilt_sqlite=bool(rebuild_sqlite),
        vacuumed=bool(vacuum),
        cold_query_index_path=str(cold_query_index_path),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        summary=summary,
        suggestions=suggestions,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "compression_records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "compression_records", rows[:120])
    return record


def _query_ops_center_cold_archive_impl(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    month: str = "",
    limit: int = 80,
) -> list[dict[str, Any]]:
    root = _hub._get_project_root(project_root)
    keyword_text = str(keyword or "").strip().lower()
    month_text = str(month or "").strip()
    results: list[dict[str, Any]] = []
    for record in _list_ops_center_compression_records_impl(project_root=root):
        index_path = Path(record.cold_query_index_path)
        if not index_path.is_file():
            continue
        payload = _hub._read_json(index_path, {})
        for item in list(payload.get("items") or []):
            if not isinstance(item, dict):
                continue
            haystack = json.dumps(item, ensure_ascii=False).lower()
            if keyword_text and keyword_text not in haystack:
                continue
            if month_text and str(item.get("month", "")) != month_text:
                continue
            enriched = dict(item)
            enriched["compression_id"] = record.compression_id
            enriched["archive_zip_path"] = record.archive_zip_path
            results.append(enriched)
            if len(results) >= max(int(limit or 80), 1):
                return results
    return results
