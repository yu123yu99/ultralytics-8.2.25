"""Ops governance root-cause graph implementations."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub_records import OpsRootCauseGraph
from yolov8.governance.ops_governance_config import _list_ops_config_approval_sla_reminders_impl
from yolov8.governance.ops_governance_ledger import _list_ops_ledger_slow_queries_impl


def _build_ops_root_cause_graph_impl(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    days: int = 30,
) -> OpsRootCauseGraph:
    root = _hub._get_project_root(project_root)
    cutoff = datetime.now() - timedelta(days=max(1, int(days or 30)))
    keyword_text = str(keyword or "").strip().lower()
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def match_text(*parts: Any) -> bool:
        if not keyword_text:
            return True
        return keyword_text in " ".join(str(part or "") for part in parts).lower()

    def add_node(
        kind: str,
        node_id: str,
        title: str,
        summary: str,
        occurred_at: str,
        severity: str = "提醒",
        ref: str = "",
        tags: list[str] | None = None,
    ) -> None:
        parsed = _hub._parse_time(occurred_at)
        if parsed is not None and parsed < cutoff:
            return
        if not match_text(title, summary, kind, " ".join(tags or [])):
            return
        nodes.append(
            {
                "id": node_id,
                "kind": kind,
                "title": title,
                "summary": summary,
                "occurred_at": occurred_at or _hub._now_text(),
                "severity": severity,
                "reference_path": ref,
                "tags": list(tags or []),
            }
        )

    for item in _list_ops_ledger_slow_queries_impl(project_root=root, limit=80):
        add_node("慢查询", item.query_id, f"SQLite 慢查询：{item.query or '-'}", item.summary, item.created_at, "中", tags=["SQLite", "慢查询"])
    for item in _list_ops_config_approval_sla_reminders_impl(project_root=root, limit=80):
        add_node("审批SLA", item.reminder_id, item.title, item.summary, item.created_at, item.severity, item.markdown_path, ["审批", item.approval_id])
    for item in _hub.list_runtime_guard_alert_events(project_root=root, limit=80):
        add_node(
            "运行守护",
            str(getattr(item, "event_id", "") or _hub._sha1_text(str(item))[:12]),
            str(getattr(item, "summary", "") or "运行守护告警"),
            str(getattr(item, "details", "") or ""),
            str(getattr(item, "created_at", "") or ""),
            str(getattr(item, "severity", "") or "提醒"),
            str(getattr(item, "report_path", "") or ""),
            [str(getattr(item, "category", "") or "")],
        )
    for item in _hub.list_alert_tickets(project_root=root)[:80]:
        add_node(
            "告警工单",
            str(getattr(item, "ticket_id", "") or getattr(item, "id", "") or _hub._sha1_text(str(item))[:12]),
            str(getattr(item, "title", "") or getattr(item, "rule_name", "") or "告警工单"),
            str(getattr(item, "summary", "") or getattr(item, "note", "") or ""),
            str(getattr(item, "created_at", "") or getattr(item, "updated_at", "") or ""),
            str(getattr(item, "severity", "") or "提醒"),
            str(getattr(item, "report_path", "") or getattr(item, "clip_path", "") or ""),
            [str(getattr(item, "camera_id", "") or ""), str(getattr(item, "status", "") or "")],
        )
    for item in _hub.list_model_release_records(project_root=root)[:80]:
        add_node(
            "模型发布",
            str(getattr(item, "release_id", "") or _hub._sha1_text(str(item))[:12]),
            str(getattr(item, "model_path", "") or "模型发布"),
            str(getattr(item, "summary", "") or getattr(item, "status", "") or ""),
            str(getattr(item, "published_at", "") or getattr(item, "created_at", "") or ""),
            "中",
            str(getattr(item, "report_path", "") or ""),
            ["模型发布", str(getattr(item, "status", "") or "")],
        )
    sorted_nodes = sorted(nodes, key=lambda item: str(item.get("occurred_at", "")), reverse=True)[:120]
    for left in sorted_nodes:
        for right in sorted_nodes:
            if left["id"] == right["id"]:
                continue
            common_tags = set(left.get("tags") or []) & set(right.get("tags") or [])
            if common_tags:
                edges.append({"from": left["id"], "to": right["id"], "relation": f"共享线索：{'、'.join(sorted(common_tags)[:3])}"})
                continue
            if left["kind"] == "模型发布" and right["kind"] in {"告警工单", "运行守护"}:
                edges.append({"from": left["id"], "to": right["id"], "relation": "模型发布后现场指标可能发生变化"})
            elif left["kind"] == "慢查询" and right["kind"] == "审批SLA":
                edges.append({"from": left["id"], "to": right["id"], "relation": "治理响应变慢可能影响审批处理"})
        if len(edges) >= 160:
            break
    high_count = sum(1 for item in sorted_nodes if item.get("severity") in {"严重", "高"})
    risk_level = "高" if high_count else ("中" if len(sorted_nodes) >= 5 else "提醒")
    suggestions = [
        "优先从高风险节点开始排查，并查看与其相连的模型发布、摄像头或审批节点。",
        "如果模型发布后告警或 FPS 异常增加，建议进入上线效果复盘或回滚审批。",
        "如果慢查询和审批 SLA 同时出现，建议先执行 SQLite 索引健康自修复。",
    ]
    graph_id = f"ops_root_cause_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "root_cause"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{graph_id}.md"
    html_path = report_dir / f"{graph_id}.html"
    pdf_path = report_dir / f"{graph_id}.pdf"
    json_path = report_dir / f"{graph_id}.json"
    summary = f"根因图生成完成：节点 {len(sorted_nodes)} 个，关系 {len(edges)} 条，高风险节点 {high_count} 个。"
    lines = [
        "# 异常根因关系图",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 关键词：{keyword or '-'}",
        f"- 周期：近 {days} 天",
        f"- 风险：{risk_level}",
        f"- 摘要：{summary}",
        "",
        "## 节点",
    ]
    lines.extend(
        [f"- [{item['kind']}] {item['title']} | {item['severity']} | {item['occurred_at']} | {item['summary']}" for item in sorted_nodes]
        or ["- 暂无异常节点。"]
    )
    lines.extend(
        [
            "",
            "## 关系",
            *([f"- {edge['from']} -> {edge['to']}：{edge['relation']}" for edge in edges[:80]] or ["- 暂无明确关系。"]),
            "",
            "## 建议",
            *[f"- {item}" for item in suggestions],
        ]
    )
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, "异常根因关系图"), encoding="utf-8")
    _hub._write_pdf_report(pdf_path, "异常根因关系图", [line for line in markdown_text.splitlines() if line.strip()])
    graph = OpsRootCauseGraph(
        graph_id=graph_id,
        generated_at=_hub._now_text(),
        keyword=str(keyword or ""),
        days=int(days or 30),
        risk_level=risk_level,
        nodes=sorted_nodes,
        edges=edges[:160],
        summary=summary,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        suggestions=suggestions,
    )
    _hub._write_json(json_path, asdict(graph))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "root_cause_graphs")
    rows.insert(0, asdict(graph))
    _hub._write_list_payload(_hub._ops_governance_path(root), "root_cause_graphs", rows[:120])
    return graph


def _list_ops_root_cause_graphs_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsRootCauseGraph]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "root_cause_graphs", OpsRootCauseGraph)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records
