"""Index health implementations for ops governance ledger."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from yolov8.utils.ops_feature_hub_records import OpsLedgerIndexHealthAdvice
from yolov8.governance.ops_governance_ledger_shared import _hub
from yolov8.governance.ops_governance_ledger_sync import (
    _list_ops_ledger_slow_queries_impl,
    _list_ops_ledger_sync_metrics_impl,
)


def _analyze_ops_ledger_index_health_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsLedgerIndexHealthAdvice:
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    metrics = _list_ops_ledger_sync_metrics_impl(project_root=root, limit=30)
    slow_queries = _list_ops_ledger_slow_queries_impl(project_root=root, limit=30)
    failed_count = sum(1 for item in metrics if item.status == "失败")
    durations = [float(item.duration_ms or 0.0) for item in metrics if item.status == "成功"]
    avg_duration = round(_hub._average_values(durations[:10]), 2) if durations else 0.0
    db_size = db_path.stat().st_size if db_path.exists() else 0
    record_count = 0
    if db_path.exists():
        try:
            with sqlite3.connect(db_path) as conn:
                _hub._ensure_ops_ledger_schema(conn)
                record_count = int(conn.execute("SELECT COUNT(*) FROM ops_records").fetchone()[0])
        except Exception:
            failed_count += 1
    actions: list[str] = []
    if not db_path.exists():
        actions.append("立即执行全量 SQLite 台账同步，生成基础索引。")
    if failed_count:
        actions.append("执行索引自修复：全量重建 SQLite 镜像并压缩数据库。")
    if len(slow_queries) >= 3 or avg_duration >= 1000:
        actions.append("建议在搜索时增加模块、状态或时间范围筛选，并安排 SQLite 维护。")
    if db_size >= 50 * 1024 * 1024:
        actions.append("执行长期数据压缩，将冷数据归档到查询索引中。")
    if not actions:
        actions.append("当前 SQLite 索引健康，继续保持自动增量同步即可。")
    status = "需维护" if failed_count or not db_path.exists() else ("关注" if len(slow_queries) >= 3 or avg_duration >= 1000 else "健康")
    risk_level = "高风险" if status == "需维护" else ("中风险" if status == "关注" else "低风险")
    advice_id = f"ops_ledger_health_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "ledger_health"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{advice_id}.md"
    json_path = report_dir / f"{advice_id}.json"
    summary = f"SQLite 索引状态：{status}，慢查询 {len(slow_queries)} 条，同步失败 {failed_count} 次，记录 {record_count} 条。"
    lines = [
        "# SQLite 索引健康自修复建议",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 状态：{status}",
        f"- 风险：{risk_level}",
        f"- 平均同步耗时：{avg_duration:.1f} ms",
        f"- SQLite 体积：{_hub._format_bytes(db_size)}",
        f"- 索引记录：{record_count}",
        "",
        "## 建议动作",
        *[f"- {item}" for item in actions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsLedgerIndexHealthAdvice(
        advice_id=advice_id,
        generated_at=_hub._now_text(),
        status=status,
        risk_level=risk_level,
        slow_query_count=len(slow_queries),
        failed_sync_count=failed_count,
        avg_sync_duration_ms=avg_duration,
        db_size_bytes=int(db_size or 0),
        record_count=record_count,
        recommended_actions=actions,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "ledger_health_advices")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "ledger_health_advices", rows[:120])
    return record


def _list_ops_ledger_index_health_advices_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsLedgerIndexHealthAdvice]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "ledger_health_advices",
        OpsLedgerIndexHealthAdvice,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "_analyze_ops_ledger_index_health_impl",
    "_list_ops_ledger_index_health_advices_impl",
]
