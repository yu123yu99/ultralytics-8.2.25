"""Configuration approval helpers for ops governance."""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsConfigApprovalSlaReminderRecord,
    OpsConfigChangeApprovalRecord,
)
from yolov8.utils.ops_operator import resolve_ops_operator


logger = logging.getLogger(__name__)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _list_ops_config_change_approvals_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsConfigChangeApprovalRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "config_change_approvals",
        OpsConfigChangeApprovalRecord,
    )
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def _query_ops_config_change_approvals_impl(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    status: str = "",
    risk_level: str = "",
    change_type: str = "",
    limit: int | None = None,
) -> list[OpsConfigChangeApprovalRecord]:
    records = _list_ops_config_change_approvals_impl(project_root=project_root)
    query_text = str(query or "").strip().lower()
    if query_text:
        records = [
            item
            for item in records
            if query_text
            in " ".join(
                [
                    item.approval_id,
                    item.impact_report_id,
                    item.change_type,
                    item.target,
                    item.status,
                    item.preview_summary,
                    item.execution_summary,
                    item.note,
                    " ".join(item.decision_log or []),
                ]
            ).lower()
        ]
    status_text = str(status or "").strip()
    if status_text and status_text not in {"全部", "all"}:
        records = [item for item in records if item.status == status_text]
    risk_text = str(risk_level or "").strip()
    if risk_text and risk_text not in {"全部", "all"}:
        records = [item for item in records if item.risk_level == risk_text]
    type_text = str(change_type or "").strip()
    if type_text and type_text not in {"全部", "all"}:
        records = [item for item in records if item.change_type == type_text]
    return records[:limit] if limit else records


def _export_ops_config_change_approvals_impl(
    *,
    project_root: str | Path | None = None,
    query: str = "",
    status: str = "",
    risk_level: str = "",
    change_type: str = "",
) -> dict[str, Any]:
    root = _hub._get_project_root(project_root)
    records = _query_ops_config_change_approvals_impl(
        project_root=root,
        query=query,
        status=status,
        risk_level=risk_level,
        change_type=change_type,
    )
    export_id = f"ops_config_approval_export_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    export_dir = _hub._ops_center_dir(root) / "governance" / "config_approval_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_path = export_dir / f"{export_id}.csv"
    markdown_path = export_dir / f"{export_id}.md"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _hub.csv.writer(handle)
        writer.writerow(["审批编号", "更新时间", "变更类型", "目标", "风险", "状态", "预演摘要", "执行复盘"])
        for item in records:
            writer.writerow(
                [
                    item.approval_id,
                    item.updated_at,
                    item.change_type,
                    item.target,
                    item.risk_level,
                    item.status,
                    item.preview_summary,
                    item.execution_summary,
                ]
            )
    lines = [
        "# 配置变更审批台账导出",
        "",
        f"- 导出时间：{_hub._now_text()}",
        f"- 记录数量：{len(records)}",
        f"- 状态筛选：{status or '全部'}",
        f"- 风险筛选：{risk_level or '全部'}",
        f"- 类型筛选：{change_type or '全部'}",
        "",
        "## 审批记录",
    ]
    lines.extend(
        [
            f"- {item.updated_at} | {item.change_type} | {item.target or '-'} | {item.risk_level} | {item.status} | {item.execution_summary or item.preview_summary}"
            for item in records
        ]
        or ["- 暂无审批记录。"]
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return {
        "export_id": export_id,
        "created_at": _hub._now_text(),
        "record_count": len(records),
        "csv_path": str(csv_path),
        "markdown_path": str(markdown_path),
    }


def _approve_ops_config_change_approval_impl(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    execute: bool = False,
) -> OpsConfigChangeApprovalRecord:
    root = _hub._get_project_root(project_root)
    record = next((item for item in _list_ops_config_change_approvals_impl(project_root=root) if item.approval_id == approval_id), None)
    if record is None:
        raise KeyError(f"未找到配置变更审批单：{approval_id}")
    resolved_operator = resolve_ops_operator(operator)
    record.status = "已批准"
    record.updated_at = _hub._now_text()
    record.decision_log.append(f"{record.updated_at} {resolved_operator} 批准审批单。{note}".strip())
    if execute:
        _hub._write_ops_config_change_approval_record(root, record)
        return _execute_ops_config_change_approval_impl(approval_id, project_root=root, operator=resolved_operator, note=note)
    return _hub._write_ops_config_change_approval_record(root, record)


def _execute_ops_config_change_approval_impl(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
) -> OpsConfigChangeApprovalRecord:
    root = _hub._get_project_root(project_root)
    record = next((item for item in _list_ops_config_change_approvals_impl(project_root=root) if item.approval_id == approval_id), None)
    if record is None:
        raise KeyError(f"未找到配置变更审批单：{approval_id}")
    resolved_operator = resolve_ops_operator(operator)
    review_id = ""
    execution_summary = "已记录执行留痕；实际配置变更仍由对应业务页面执行。"
    if record.change_type in {"model_default_switch", "model_publish", "模型默认切换", "模型发布"}:
        try:
            review = _hub.build_model_release_effect_review_v2(project_root=root)
            review_id = review.report_id
            execution_summary = f"已生成模型上线效果复盘：{review.verdict}，建议：{review.keep_recommendation}。"
        except Exception as exc:
            execution_summary = f"已记录执行留痕，但自动复盘生成失败：{exc}"
    else:
        followup = _hub.estimate_ops_config_change_impact(
            project_root=root,
            change_type=record.change_type,
            target=record.target,
            persist=False,
        )
        execution_summary = f"已完成执行后影响复核：{followup.summary}"
    record.status = "已执行并复盘"
    record.updated_at = _hub._now_text()
    record.execution_summary = execution_summary
    record.review_report_id = review_id
    record.decision_log.append(f"{record.updated_at} {resolved_operator} 记录执行复盘。{note}".strip())
    return _hub._write_ops_config_change_approval_record(root, record)


def _reject_ops_config_change_approval_impl(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    reason: str = "",
) -> OpsConfigChangeApprovalRecord:
    root = _hub._get_project_root(project_root)
    record = next((item for item in _list_ops_config_change_approvals_impl(project_root=root) if item.approval_id == approval_id), None)
    if record is None:
        raise KeyError(f"未找到配置变更审批单：{approval_id}")
    resolved_operator = resolve_ops_operator(operator)
    record.status = "已驳回"
    record.updated_at = _hub._now_text()
    record.decision_log.append(f"{record.updated_at} {resolved_operator} 驳回审批单。原因：{reason or '未填写'}")
    return _hub._write_ops_config_change_approval_record(root, record)


def _generate_ops_config_approval_sla_reminders_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsConfigApprovalSlaReminderRecord]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    existing = {
        str(row.get("reminder_id", "")): row
        for row in _hub._read_list_payload(_hub._ops_governance_path(root), "config_approval_sla_reminders")
        if isinstance(row, dict)
    }
    reminders: list[OpsConfigApprovalSlaReminderRecord] = []
    for approval in _list_ops_config_change_approvals_impl(project_root=root):
        if approval.status in {"已驳回", "已执行并复盘"}:
            continue
        due_dt = _hub._parse_time(approval.due_at)
        if due_dt is None:
            base = _hub._parse_time(approval.created_at) or current
            due_dt = base + timedelta(hours=max(int(approval.sla_hours or 24), 1))
            approval.due_at = _hub._now_text(due_dt)
        needs_review = approval.status == "已批准" and not str(approval.execution_summary or "").strip()
        overdue = current >= due_dt or needs_review
        if not overdue:
            continue
        title = "审批已批准但复盘未完成" if needs_review else "审批超时未处理"
        severity = "高风险" if approval.risk_level == "高风险" or (current - due_dt) >= timedelta(hours=24) else "提醒"
        reminder_id = f"ops_config_sla_{_hub._sha1_text(approval.approval_id + title)[:16]}"
        previous = existing.get(reminder_id, {})
        report_dir = _hub._ops_center_dir(root) / "governance" / "config_approval_sla"
        report_dir.mkdir(parents=True, exist_ok=True)
        markdown_path = report_dir / f"{reminder_id}.md"
        summary = (
            f"{approval.change_type} / {approval.target or '-'}：{title}，"
            f"SLA 截止 {approval.due_at or _hub._now_text(due_dt)}。"
        )
        suggestions = [
            "进入配置审批详情页查看审批留痕和影响摘要。",
            "若已完成现场执行，请补充执行复盘；若暂不执行，请驳回并填写原因。",
        ]
        lines = [
            "# 配置审批 SLA 提醒",
            "",
            f"- 生成时间：{_hub._now_text(current)}",
            f"- 审批编号：{approval.approval_id}",
            f"- 标题：{title}",
            f"- 摘要：{summary}",
            "",
            "## 建议",
            *[f"- {item}" for item in suggestions],
        ]
        markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        reminder = OpsConfigApprovalSlaReminderRecord(
            reminder_id=reminder_id,
            created_at=str(previous.get("created_at") or _hub._now_text(current)),
            approval_id=approval.approval_id,
            due_at=approval.due_at or _hub._now_text(due_dt),
            severity=severity,
            title=title,
            summary=summary,
            markdown_path=str(markdown_path),
            suggestions=suggestions,
        )
        approval.overdue = True
        approval.reminder_count = max(
            int(approval.reminder_count or 0),
            int(previous.get("reminder_count", 0) or 0),
        ) + (0 if previous else 1)
        approval.last_reminded_at = _hub._now_text(current)
        _hub._write_ops_config_change_approval_record(root, approval)
        reminders.append(reminder)
    rows = [asdict(item) for item in reminders]
    _hub._write_list_payload(_hub._ops_governance_path(root), "config_approval_sla_reminders", rows[:120])
    if reminders:
        try:
            _hub.sync_ops_message_inbox(project_root=root)
        except Exception as exc:
            logger.warning("Failed to synchronize config approval reminders to inbox: %s", exc)
    return reminders


def _list_ops_config_approval_sla_reminders_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsConfigApprovalSlaReminderRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "config_approval_sla_reminders",
        OpsConfigApprovalSlaReminderRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records
