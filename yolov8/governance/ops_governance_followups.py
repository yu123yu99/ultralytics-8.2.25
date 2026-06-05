"""Governance follow-up helpers extracted from the ops compatibility hub."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub import (
    OpsCapacityFollowupRecord,
    OpsKnowledgeAutoLearningRecord,
    OpsReportReceiptRecord,
    OpsRootCauseInvestigationRecord,
)


def _compat():
    from yolov8.utils import ops_feature_hub_compat

    return ops_feature_hub_compat


def _hub():
    from yolov8.utils import ops_feature_hub

    return ops_feature_hub


def _get_project_root(*args: Any, **kwargs: Any):
    return _compat()._get_project_root(*args, **kwargs)


def _now_text(*args: Any, **kwargs: Any):
    return _compat()._now_text(*args, **kwargs)


def _phase16_summary_path(*args: Any, **kwargs: Any):
    return _compat()._phase16_summary_path(*args, **kwargs)


def _phase16_write_markdown(*args: Any, **kwargs: Any) -> None:
    return _compat()._phase16_write_markdown(*args, **kwargs)


def _write_json(*args: Any, **kwargs: Any) -> None:
    return _compat()._write_json(*args, **kwargs)


def _read_list_payload(*args: Any, **kwargs: Any):
    return _compat()._read_list_payload(*args, **kwargs)


def _write_list_payload(*args: Any, **kwargs: Any) -> None:
    return _compat()._write_list_payload(*args, **kwargs)


def _list_records_from_index(*args: Any, **kwargs: Any):
    return _compat()._list_records_from_index(*args, **kwargs)


def _ops_governance_path(*args: Any, **kwargs: Any):
    return _compat()._ops_governance_path(*args, **kwargs)


def refresh_ops_knowledge_base(*args: Any, **kwargs: Any):
    return _hub().refresh_ops_knowledge_base(*args, **kwargs)


def build_ops_root_cause_graph(*args: Any, **kwargs: Any):
    return _hub().build_ops_root_cause_graph(*args, **kwargs)


def list_ops_governance_inspection_runs(*args: Any, **kwargs: Any):
    return _hub().list_ops_governance_inspection_runs(*args, **kwargs)


def generate_ops_capacity_forecast(*args: Any, **kwargs: Any):
    return _hub().generate_ops_capacity_forecast(*args, **kwargs)


def run_ops_knowledge_auto_learning(
    *,
    project_root: str | Path | None = None,
) -> OpsKnowledgeAutoLearningRecord:
    root = _get_project_root(project_root)
    articles = refresh_ops_knowledge_base(project_root=root)
    run_id = f"ops_knowledge_learn_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    markdown_path = _phase16_summary_path(root, "knowledge_auto_learning", run_id, "md")
    json_path = _phase16_summary_path(root, "knowledge_auto_learning", run_id, "json")
    top_titles = [item.title for item in articles[:5]]
    summary = f"本次共沉淀/刷新 {len(articles)} 条运维知识条目。"
    _phase16_write_markdown(
        markdown_path,
        "知识库自动学习",
        [
            f"- 生成时间：{_now_text()}",
            f"- 条目数量：{len(articles)}",
            f"- 摘要：{summary}",
            "",
            "## 高频条目",
            *[f"- {item}" for item in top_titles],
        ],
    )
    record = OpsKnowledgeAutoLearningRecord(
        run_id=run_id,
        generated_at=_now_text(),
        article_count=len(articles),
        summary=summary,
        top_titles=top_titles,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_ops_governance_path(root), "knowledge_auto_learning_runs")
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "knowledge_auto_learning_runs", rows[:60])
    return record


def _write_ops_root_cause_investigation(root: Path, record: OpsRootCauseInvestigationRecord) -> OpsRootCauseInvestigationRecord:
    markdown_path = Path(record.markdown_path) if record.markdown_path else _phase16_summary_path(root, "root_cause_investigations", record.investigation_id, "md")
    json_path = Path(record.json_path) if record.json_path else _phase16_summary_path(root, "root_cause_investigations", record.investigation_id, "json")
    lines = [
        f"- 调查编号：{record.investigation_id}",
        f"- 创建时间：{record.created_at}",
        f"- 更新时间：{record.updated_at}",
        f"- 标题：{record.title}",
        f"- 根因图：{record.graph_id or '-'}",
        f"- 关键词：{record.keyword or '-'}",
        f"- 状态：{record.status}",
        f"- 结论：{record.conclusion or '-'}",
        f"- 备注：{record.note or '-'}",
    ]
    _phase16_write_markdown(markdown_path, "根因图调查会话中心", lines)
    record.markdown_path = str(markdown_path)
    record.json_path = str(json_path)
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_ops_governance_path(root), "root_cause_investigations")
    rows = [row for row in rows if not (isinstance(row, dict) and str(row.get("investigation_id", "")) == record.investigation_id)]
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "root_cause_investigations", rows[:120])
    return record


def save_ops_root_cause_investigation(
    title: str,
    *,
    project_root: str | Path | None = None,
    graph_id: str = "",
    keyword: str = "",
    note: str = "",
    status: str = "待复盘",
) -> OpsRootCauseInvestigationRecord:
    root = _get_project_root(project_root)
    graph = None
    if not str(graph_id or "").strip():
        graph = build_ops_root_cause_graph(project_root=root, keyword=keyword)
        graph_id = graph.graph_id
    current = _now_text()
    record = OpsRootCauseInvestigationRecord(
        investigation_id=f"ops_investigation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        created_at=current,
        updated_at=current,
        title=str(title or "根因图调查单").strip() or "根因图调查单",
        graph_id=str(graph_id or ""),
        keyword=str(keyword or ""),
        note=str(note or ""),
        status=str(status or "待复盘"),
    )
    if graph is not None and not record.note:
        record.note = graph.summary
    return _write_ops_root_cause_investigation(root, record)


def list_ops_root_cause_investigations(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsRootCauseInvestigationRecord]:
    records = _list_records_from_index(_ops_governance_path(project_root), "root_cause_investigations", OpsRootCauseInvestigationRecord)
    records = sorted(records, key=lambda item: item.updated_at or item.created_at, reverse=True)
    return records[:limit] if limit else records


def review_ops_root_cause_investigation(
    investigation_id: str,
    *,
    project_root: str | Path | None = None,
    conclusion: str = "",
    note: str = "",
    status: str = "已复盘",
) -> OpsRootCauseInvestigationRecord:
    root = _get_project_root(project_root)
    records = list_ops_root_cause_investigations(project_root=root)
    record = next((item for item in records if item.investigation_id == str(investigation_id or "").strip()), None)
    if record is None:
        raise KeyError(f"未找到调查会话：{investigation_id}")
    record.updated_at = _now_text()
    if conclusion:
        record.conclusion = str(conclusion)
    if note:
        record.note = str(note)
    record.status = str(status or record.status or "已复盘")
    return _write_ops_root_cause_investigation(root, record)


def _write_ops_report_receipt(root: Path, record: OpsReportReceiptRecord) -> OpsReportReceiptRecord:
    markdown_path = Path(record.report_path) if str(record.report_path or "").endswith(".md") else _phase16_summary_path(root, "report_receipts", record.receipt_id, "md")
    json_path = _phase16_summary_path(root, "report_receipts", record.receipt_id, "json")
    lines = [
        f"- 回执编号：{record.receipt_id}",
        f"- 报告类型：{record.report_type}",
        f"- 报告编号：{record.report_id}",
        f"- 生成时间：{record.generated_at}",
        f"- 签收状态：{record.signoff_status}",
        f"- 已读次数：{record.read_count}",
        f"- 催办次数：{record.reminder_count}",
        f"- 摘要：{record.summary or '-'}",
        f"- 备注：{record.note or '-'}",
    ]
    _phase16_write_markdown(markdown_path, "报告签收与回执中心", lines)
    record.report_path = str(markdown_path)
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_ops_governance_path(root), "report_receipts")
    rows = [row for row in rows if not (isinstance(row, dict) and str(row.get("receipt_id", "")) == record.receipt_id)]
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "report_receipts", rows[:160])
    return record


def list_ops_report_receipts(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsReportReceiptRecord]:
    records = _list_records_from_index(_ops_governance_path(project_root), "report_receipts", OpsReportReceiptRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def sync_ops_report_receipts(
    *,
    project_root: str | Path | None = None,
    limit_per_type: int = 20,
) -> list[OpsReportReceiptRecord]:
    root = _get_project_root(project_root)
    existing = {item.receipt_id: item for item in list_ops_report_receipts(project_root=root)}
    for run in list_ops_governance_inspection_runs(project_root=root, limit=limit_per_type):
        receipt_id = f"receipt_governance_{run.run_id}"
        record = existing.get(
            receipt_id,
            OpsReportReceiptRecord(
                receipt_id=receipt_id,
                report_type="治理日报",
                report_id=str(run.run_id),
                generated_at=str(getattr(run, "generated_at", "") or _now_text()),
                summary=str(getattr(run, "summary", "") or "治理中心自动巡检日报已生成。"),
                report_path=str(getattr(run, "markdown_path", "") or ""),
                source_module="ops_governance",
            ),
        )
        existing[receipt_id] = _write_ops_report_receipt(root, record)
    return list_ops_report_receipts(project_root=root, limit=limit_per_type * 3)


def mark_ops_report_receipt_read(
    receipt_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsReportReceiptRecord:
    root = _get_project_root(project_root)
    record = next((item for item in list_ops_report_receipts(project_root=root) if item.receipt_id == str(receipt_id or "").strip()), None)
    if record is None:
        raise KeyError(f"未找到报告回执：{receipt_id}")
    record.read_count = int(record.read_count or 0) + 1
    record.last_read_at = _now_text()
    return _write_ops_report_receipt(root, record)


def signoff_ops_report_receipt(
    receipt_id: str,
    *,
    project_root: str | Path | None = None,
    signed_by: str = "GUI",
    note: str = "",
) -> OpsReportReceiptRecord:
    root = _get_project_root(project_root)
    record = next((item for item in list_ops_report_receipts(project_root=root) if item.receipt_id == str(receipt_id or "").strip()), None)
    if record is None:
        raise KeyError(f"未找到报告回执：{receipt_id}")
    record.signoff_status = "已签收"
    record.signed_by = str(signed_by or "GUI")
    record.signed_at = _now_text()
    if note:
        record.note = str(note)
    return _write_ops_report_receipt(root, record)


def remind_ops_report_receipt(
    receipt_id: str,
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> OpsReportReceiptRecord:
    root = _get_project_root(project_root)
    record = next((item for item in list_ops_report_receipts(project_root=root) if item.receipt_id == str(receipt_id or "").strip()), None)
    if record is None:
        raise KeyError(f"未找到报告回执：{receipt_id}")
    record.reminder_count = int(record.reminder_count or 0) + 1
    record.last_reminded_at = _now_text()
    if note:
        record.note = str(note)
    return _write_ops_report_receipt(root, record)


def run_ops_capacity_followups(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
) -> list[OpsCapacityFollowupRecord]:
    root = _get_project_root(project_root)
    forecast = generate_ops_capacity_forecast(project_root=root, days=days)
    action_type = "archive_ops_center" if forecast.risk_level == "高" else "vacuum_sqlite"
    title = "推荐执行归档压缩" if forecast.risk_level == "高" else "推荐执行 SQLite 维护"
    record = OpsCapacityFollowupRecord(
        followup_id=f"ops_capacity_followup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        created_at=_now_text(),
        forecast_id=forecast.forecast_id,
        action_type=action_type,
        title=title,
        severity=forecast.risk_level if forecast.risk_level in {"高", "中"} else "提醒",
        status="待处理",
        summary=forecast.summary,
        target_page="ops_governance_center",
        reference_path=forecast.markdown_path,
        suggestion=(forecast.suggestions[0] if forecast.suggestions else "建议先执行归档或压缩，再观察容量趋势。"),
    )
    rows = _read_list_payload(_ops_governance_path(root), "capacity_followups")
    rows.insert(0, asdict(record))
    _write_list_payload(_ops_governance_path(root), "capacity_followups", rows[:120])
    return list_ops_capacity_followups(project_root=root, limit=20)


def list_ops_capacity_followups(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCapacityFollowupRecord]:
    records = _list_records_from_index(_ops_governance_path(project_root), "capacity_followups", OpsCapacityFollowupRecord)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

__all__ = [
    "run_ops_knowledge_auto_learning",
    "save_ops_root_cause_investigation",
    "list_ops_root_cause_investigations",
    "review_ops_root_cause_investigation",
    "list_ops_report_receipts",
    "sync_ops_report_receipts",
    "mark_ops_report_receipt_read",
    "signoff_ops_report_receipt",
    "remind_ops_report_receipt",
    "run_ops_capacity_followups",
    "list_ops_capacity_followups",
]
