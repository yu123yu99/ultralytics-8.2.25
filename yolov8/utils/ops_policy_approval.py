"""Ops policy approval workflow and impact analysis implementations."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyApprovalPreviewRecord,
    OpsPolicyApprovalRecord,
    OpsPolicyImpactAnalysis,
)
from yolov8.utils.ops_policy_metrics import (
    _ops_policy_action_metrics,
    _ops_policy_estimated_risk_reduction,
)
from yolov8.utils.ops_policy_orchestration import (
    _list_ops_policy_orchestration_runs_impl,
    _list_ops_policy_rollbacks_impl,
    _run_ops_policy_orchestration_impl,
    _simulate_ops_policy_orchestration_impl,
)
from yolov8.utils.ops_policy_reporting import _write_ops_policy_approval_report
from yolov8.utils.ops_policy_runtime import _sync_ops_policy_inbox
from yolov8.utils.ops_policy_storage import (
    _list_policy_records,
    _policy_path,
    _read_policy_rows,
    _write_policy_rows,
)
from yolov8.utils.ops_operator import resolve_ops_operator


def _create_ops_policy_approval_from_preview_impl(
    preview_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    conclusion: str = "",
) -> OpsPolicyApprovalRecord:
    root = _hub._get_project_root(project_root)
    previews = _list_ops_policy_approval_previews_impl(project_root=root, limit=200)
    preview = next((item for item in previews if item.preview_id == preview_id), None)
    if preview is None:
        raise KeyError(f"未找到策略审批预演：{preview_id}")
    path = _policy_path(root)
    rows = _read_policy_rows(root, "approvals")
    payload: dict[str, Any] | None = None
    target_index = -1
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("preview_id", "")) != str(preview_id):
            continue
        if str(row.get("status", "") or "") in {"已执行", "已驳回"}:
            continue
        payload = dict(row)
        target_index = index
        break
    now_text = _hub._now_text()
    resolved_operator = resolve_ops_operator(operator)
    resolved_note = str(note or "").strip()
    resolved_conclusion = str(conclusion or "").strip() or ("建议执行" if bool(preview.approval_required) else "建议观察")
    summary = f"{preview.rule_name} / {preview.site_name or '全局'} / {'建议审批' if preview.approval_required else '建议观察'}"
    log_line = f"{now_text} 创建审批单：{resolved_operator}；备注：{resolved_note or '无'}；结论：{resolved_conclusion}"
    if payload is None:
        payload = {
            "approval_id": f"ops_policy_approval_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(preview_id)[:6]}",
            "created_at": now_text,
            "updated_at": now_text,
            "preview_id": preview.preview_id,
            "rule_id": preview.rule_id,
            "rule_name": preview.rule_name,
            "site_id": preview.site_id,
            "site_name": preview.site_name,
            "status": "待审批",
            "note": resolved_note,
            "conclusion": resolved_conclusion,
            "summary": summary,
            "blockers": list(preview.blockers or []),
            "action_preview": list(preview.action_preview or []),
            "matched_signal_count": int(preview.matched_signal_count or 0),
            "preview_path": preview.markdown_path,
            "report_path": "",
            "approved_by": "",
            "approved_at": "",
            "rejected_by": "",
            "rejected_at": "",
            "rejection_reason": "",
            "executed_at": "",
            "execution_id": "",
            "execution_report_path": "",
            "execution_summary": "",
            "decision_log": [log_line],
        }
    else:
        payload.update(
            {
                "updated_at": now_text,
                "note": resolved_note or str(payload.get("note", "") or ""),
                "conclusion": resolved_conclusion,
                "summary": summary,
                "blockers": list(preview.blockers or []),
                "action_preview": list(preview.action_preview or []),
                "matched_signal_count": int(preview.matched_signal_count or 0),
                "preview_path": preview.markdown_path,
                "decision_log": list(payload.get("decision_log") or []) + [log_line],
            }
        )
    approval = OpsPolicyApprovalRecord(**payload)
    approval.report_path = str(_write_ops_policy_approval_report(root, approval))
    approval_payload = asdict(approval)
    if target_index >= 0:
        rows[target_index] = approval_payload
    else:
        rows.insert(0, approval_payload)
    _write_policy_rows(root, "approvals", rows, limit=200)
    _sync_ops_policy_inbox(project_root=root)
    return approval


def _list_ops_policy_approvals_impl(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    limit: int | None = None,
) -> list[OpsPolicyApprovalRecord]:
    records = _list_policy_records(project_root, "approvals", OpsPolicyApprovalRecord)
    if status and status not in {"全部", "all"}:
        records = [item for item in records if item.status == status]
    records = sorted(records, key=lambda item: (item.updated_at or item.created_at), reverse=True)
    return records[:limit] if limit else records


def _approve_ops_policy_approval_impl(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    conclusion: str = "",
) -> OpsPolicyApprovalRecord:
    root = _hub._get_project_root(project_root)
    path = _policy_path(root)
    rows = _read_policy_rows(root, "approvals")
    payload: dict[str, Any] | None = None
    target_index = -1
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("approval_id", "")) != str(approval_id):
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise KeyError(f"未找到策略审批单：{approval_id}")
    approval = OpsPolicyApprovalRecord(**payload)
    if approval.status == "已执行":
        raise ValueError("该策略审批单已执行，无需重复处理。")
    if approval.status == "已驳回":
        raise ValueError("该策略审批单已驳回，请重新发起预演审批。")
    approver = resolve_ops_operator(operator)
    now_text = _hub._now_text()
    resolved_note = str(note or "").strip() or approval.note
    resolved_conclusion = str(conclusion or "").strip() or approval.conclusion or "审批通过并执行"
    approval.updated_at = now_text
    approval.note = resolved_note
    approval.conclusion = resolved_conclusion
    approval.approved_by = approver
    approval.approved_at = now_text
    if approval.blockers:
        approval.status = "已通过未命中"
        approval.execution_summary = "审批已通过，但预演仍存在阻断项，未自动执行。"
    else:
        produced = _run_ops_policy_orchestration_impl(
            project_root=root,
            rule_ids=[approval.rule_id],
            site_ids=[approval.site_id],
            dry_run=False,
        )
        execution = next(
            (
                item for item in produced
                if str(item.rule_id or "") == str(approval.rule_id or "")
                and str(item.site_id or "") == str(approval.site_id or "")
            ),
            produced[0] if produced else None,
        )
        if execution is None:
            approval.status = "已通过未命中"
            approval.execution_summary = "审批已通过，但当前实时信号已变化，本次未执行任何动作。"
        else:
            approval.status = "已执行"
            approval.executed_at = str(execution.executed_at or now_text)
            approval.execution_id = str(execution.execution_id or "")
            approval.execution_report_path = str(execution.markdown_path or "")
            approval.execution_summary = str(execution.summary or "策略动作已执行。")
    approval.summary = f"{approval.rule_name} / {approval.site_name or '全局'} / {approval.status}"
    approval.decision_log = list(approval.decision_log or []) + [
        f"{now_text} 审批通过：{approver}；备注：{resolved_note or '无'}；结论：{resolved_conclusion}；结果：{approval.execution_summary or approval.status}"
    ]
    approval.report_path = str(_write_ops_policy_approval_report(root, approval))
    rows[target_index] = asdict(approval)
    _write_policy_rows(root, "approvals", rows, limit=200)
    _sync_ops_policy_inbox(project_root=root)
    return approval


def _reject_ops_policy_approval_impl(
    approval_id: str,
    *,
    project_root: str | Path | None = None,
    operator: str | None = None,
    reason: str = "",
) -> OpsPolicyApprovalRecord:
    root = _hub._get_project_root(project_root)
    path = _policy_path(root)
    rows = _read_policy_rows(root, "approvals")
    payload: dict[str, Any] | None = None
    target_index = -1
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("approval_id", "")) != str(approval_id):
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise KeyError(f"未找到策略审批单：{approval_id}")
    approval = OpsPolicyApprovalRecord(**payload)
    if approval.status == "已执行":
        raise ValueError("该策略审批单已执行，不能再驳回。")
    approver = resolve_ops_operator(operator)
    resolved_reason = str(reason or "").strip() or "人工驳回，暂不执行策略动作。"
    now_text = _hub._now_text()
    approval.updated_at = now_text
    approval.status = "已驳回"
    approval.rejected_by = approver
    approval.rejected_at = now_text
    approval.rejection_reason = resolved_reason
    approval.summary = f"{approval.rule_name} / {approval.site_name or '全局'} / 已驳回"
    approval.decision_log = list(approval.decision_log or []) + [
        f"{now_text} 驳回审批：{approver}；原因：{resolved_reason}"
    ]
    approval.report_path = str(_write_ops_policy_approval_report(root, approval))
    rows[target_index] = asdict(approval)
    _write_policy_rows(root, "approvals", rows, limit=200)
    _sync_ops_policy_inbox(project_root=root)
    return approval


def _preview_ops_policy_actions_for_approval_impl(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
) -> list[OpsPolicyApprovalPreviewRecord]:
    root = _hub._get_project_root(project_root)
    simulations = _simulate_ops_policy_orchestration_impl(project_root=root, rule_ids=rule_ids, persist=False)
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration" / "approval_previews"
    report_dir.mkdir(parents=True, exist_ok=True)
    generated_at = _hub._now_text()
    records: list[OpsPolicyApprovalPreviewRecord] = []
    for simulation in simulations:
        blockers: list[str] = []
        if not simulation.would_trigger:
            blockers.append("当前信号不足，暂不建议审批执行。")
        if simulation.cooldown_blocked:
            blockers.append("策略仍处于冷却期，建议等待冷却结束后再审批。")
        high_impact_actions = [item for item in list(simulation.action_preview or []) if "暂停" in item or "工单" in item or "巡检" in item]
        approval_required = bool(simulation.would_trigger or high_impact_actions)
        suggestions = [
            "审批前请确认命中信号是否真实有效。",
            "涉及暂停同步、工单和巡检的动作建议保留审批备注。",
        ]
        preview_id = f"ops_policy_approval_preview_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(simulation.rule_id + simulation.site_id)[:6]}"
        markdown_path = report_dir / f"{preview_id}.md"
        lines = [
            "# 策略动作审批前预演",
            "",
            f"- 生成时间：{generated_at}",
            f"- 策略：{simulation.rule_name}",
            f"- 站点：{simulation.site_name or '全局'}",
            f"- 是否建议审批：{'是' if approval_required and not blockers else '否'}",
            f"- 预计触发：{'是' if simulation.would_trigger else '否'}",
            f"- 命中信号：{simulation.matched_signal_count} 条",
            "",
            "## 预计动作",
        ]
        for action in list(simulation.action_preview or []):
            lines.append(f"- {action}")
        if not simulation.action_preview:
            lines.append("- 暂无预计动作。")
        lines.extend(["", "## 阻断项"])
        lines.extend([f"- {item}" for item in blockers] or ["- 未发现审批阻断项。"])
        lines.extend(["", "## 审批建议", *[f"- {item}" for item in suggestions]])
        markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        records.append(
            OpsPolicyApprovalPreviewRecord(
                preview_id=preview_id,
                generated_at=generated_at,
                rule_id=simulation.rule_id,
                rule_name=simulation.rule_name,
                site_id=simulation.site_id,
                site_name=simulation.site_name,
                severity=simulation.severity,
                would_trigger=simulation.would_trigger,
                approval_required=approval_required and not bool(blockers),
                cooldown_blocked=simulation.cooldown_blocked,
                matched_signal_count=simulation.matched_signal_count,
                action_preview=list(simulation.action_preview or []),
                blockers=blockers,
                matched_sources=list(simulation.matched_sources or []),
                summary=f"{simulation.rule_name} 审批前预演：{'建议审批' if approval_required and not blockers else '暂不建议审批'}。",
                markdown_path=str(markdown_path),
                suggestions=suggestions,
            )
        )
    rows = _read_policy_rows(root, "approval_previews")
    rows = [asdict(item) for item in records] + rows
    _write_policy_rows(root, "approval_previews", rows, limit=200)
    return records


def _list_ops_policy_approval_previews_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyApprovalPreviewRecord]:
    records = _list_policy_records(project_root, "approval_previews", OpsPolicyApprovalPreviewRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _build_ops_policy_impact_analysis_impl(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
    now: datetime | None = None,
    persist: bool = True,
) -> OpsPolicyImpactAnalysis:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    normalized_days = max(int(days or 30), 1)
    start_at = datetime(current.year, current.month, current.day) - _hub.timedelta(days=normalized_days - 1)
    runs = [
        item for item in _list_ops_policy_orchestration_runs_impl(project_root=root, limit=2000)
        if _hub._time_in_window(item.executed_at, start_at, current)
    ]
    rollbacks = [
        item for item in _list_ops_policy_rollbacks_impl(project_root=root, limit=1000)
        if _hub._time_in_window(item.rolled_back_at, start_at, current)
    ]
    metrics = _ops_policy_action_metrics(runs)
    risk_reduction = _ops_policy_estimated_risk_reduction(runs, metrics, rollback_count=len(rollbacks))
    rule_rows: dict[str, dict[str, Any]] = {}
    site_rows: dict[str, dict[str, Any]] = {}
    for record in runs:
        rule_row = rule_rows.setdefault(
            record.rule_id or record.rule_name or "未知策略",
            {"rule_id": record.rule_id, "rule_name": record.rule_name or "未知策略", "total": 0, "high": 0, "manual_minutes_saved": 0},
        )
        rule_row["total"] += 1
        rule_row["high"] += 1 if record.severity == "高" else 0
        site_key = record.site_id or record.site_name or "全局"
        site_row = site_rows.setdefault(
            site_key,
            {"site_id": record.site_id, "site_name": record.site_name or "全局", "total": 0, "high": 0, "matched_signal_total": 0},
        )
        site_row["total"] += 1
        site_row["high"] += 1 if record.severity == "高" else 0
        site_row["matched_signal_total"] += int(record.matched_signal_count or 0)
    if rule_rows:
        per_rule_minutes = int(metrics["estimated_manual_minutes_saved"] / max(len(rule_rows), 1))
        for row in rule_rows.values():
            row["manual_minutes_saved"] = per_rule_minutes
    suggestions: list[str] = []
    if metrics["failed_action_count"] > 0:
        suggestions.append("存在失败动作，建议优先修复依赖或降低自动动作强度。")
    if len(rollbacks) > 0:
        suggestions.append("近期存在策略动作回滚，建议复盘规则阈值是否过于激进。")
    if risk_reduction >= 30:
        suggestions.append("策略编排已产生明显减负效果，建议纳入周报/月报持续留痕。")
    if not runs:
        suggestions.append("近期没有策略执行数据，建议先启用自动排程或手动执行一次预演。")
    if not suggestions:
        suggestions.append("策略编排影响平稳，建议继续观察高风险站点变化。")
    analysis_id = f"ops_policy_impact_{current.strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration" / "impact"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{analysis_id}.md"
    html_path = report_dir / f"{analysis_id}.html"
    json_path = report_dir / f"{analysis_id}.json"
    lines = [
        "# 策略编排影响分析",
        "",
        f"- 生成时间：{_hub._now_text(current)}",
        f"- 分析周期：近 {normalized_days} 天",
        f"- 策略执行：{len(runs)} 次",
        f"- 处理高风险：{sum(1 for item in runs if item.severity == '高' and not item.dry_run)} 次",
        f"- 命中信号：{sum(int(item.matched_signal_count or 0) for item in runs)} 条",
        f"- 估算节省人工：{metrics['estimated_manual_minutes_saved']} 分钟",
        f"- 估算风险压力下降：{risk_reduction:.1f} 分",
        "",
        "## 动作贡献",
    ]
    for row in list(metrics["action_rows"])[:12]:
        lines.append(f"- {row['name']}：成功 {row['success']} 次，节省 {row['manual_minutes_saved']} 分钟")
    if not metrics["action_rows"]:
        lines.append("- 暂无动作贡献数据。")
    lines.extend(["", "## 建议", *[f"- {item}" for item in suggestions]])
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, "策略编排影响分析"), encoding="utf-8")
    analysis = OpsPolicyImpactAnalysis(
        analysis_id=analysis_id,
        generated_at=_hub._now_text(current),
        days=normalized_days,
        total_runs=len(runs),
        executed_count=sum(1 for item in runs if not item.dry_run),
        dry_run_count=sum(1 for item in runs if item.dry_run),
        high_risk_handled=sum(1 for item in runs if item.severity == "高" and not item.dry_run),
        unique_site_count=len({item.site_id or item.site_name for item in runs if item.site_id or item.site_name}),
        matched_signal_total=sum(int(item.matched_signal_count or 0) for item in runs),
        ticket_count=int(metrics["ticket_count"]),
        inspection_count=int(metrics["inspection_count"]),
        sync_pause_count=int(metrics["sync_pause_count"]),
        reminder_count=int(metrics["reminder_count"]),
        weekly_note_count=int(metrics["weekly_note_count"]),
        failed_action_count=int(metrics["failed_action_count"]),
        rollback_count=len(rollbacks),
        estimated_manual_minutes_saved=int(metrics["estimated_manual_minutes_saved"]),
        estimated_risk_reduction=risk_reduction,
        action_rows=list(metrics["action_rows"]),
        rule_rows=sorted(rule_rows.values(), key=lambda item: (item["total"], item["high"]), reverse=True),
        site_rows=sorted(site_rows.values(), key=lambda item: (item["total"], item["high"]), reverse=True),
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        json_path=str(json_path),
        suggestions=suggestions,
    )
    _hub._write_json(json_path, asdict(analysis))
    if persist:
        rows = _read_policy_rows(root, "impact_analyses")
        rows.insert(0, asdict(analysis))
        _write_policy_rows(root, "impact_analyses", rows, limit=120)
    return analysis


def _list_ops_policy_impact_analyses_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyImpactAnalysis]:
    records = _list_policy_records(project_root, "impact_analyses", OpsPolicyImpactAnalysis)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records
