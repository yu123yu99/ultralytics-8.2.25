"""运维策略报告与投递 helper。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyApprovalRecord,
    OpsPolicyDigestDeliveryTemplate,
    OpsPolicyDigestReport,
    OpsPolicyExecutionRecord,
    OpsPolicyRollbackRecord,
)
from yolov8.utils.ops_policy_metrics import (
    _ops_policy_action_metrics,
    _ops_policy_estimated_risk_reduction,
)
from yolov8.utils.ops_policy_runtime import (
    _list_policy_registry_sites,
    _resolve_policy_callable,
)


def _list_policy_digest_delivery_templates(
    *,
    project_root: str | Path | None = None,
    include_builtin: bool = True,
    enabled_only: bool = False,
) -> list[OpsPolicyDigestDeliveryTemplate]:
    loader = _resolve_policy_callable(
        "list_ops_policy_digest_delivery_templates",
        module_name="yolov8.utils.ops_policy",
    )
    if callable(loader):
        return list(
            loader(
                project_root=project_root,
                include_builtin=include_builtin,
                enabled_only=enabled_only,
            )
        )
    return []


def _list_policy_orchestration_runs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyExecutionRecord]:
    loader = _resolve_policy_callable(
        "list_ops_policy_orchestration_runs",
        module_name="yolov8.utils.ops_policy",
    )
    if callable(loader):
        return list(loader(project_root=project_root, limit=limit))
    return []


def _list_policy_rollbacks(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyRollbackRecord]:
    loader = _resolve_policy_callable(
        "list_ops_policy_rollbacks",
        module_name="yolov8.utils.ops_policy",
    )
    if callable(loader):
        return list(loader(project_root=project_root, limit=limit))
    return []


def _find_ops_policy_digest_delivery_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    include_builtin: bool = True,
) -> OpsPolicyDigestDeliveryTemplate | None:
    wanted = str(template_id or "").strip()
    if not wanted:
        return None
    for item in _list_policy_digest_delivery_templates(
        project_root=project_root,
        include_builtin=include_builtin,
        enabled_only=False,
    ):
        if item.template_id == wanted:
            return item
    return None


def _build_ops_policy_digest_inbox_payloads(
    root: Path,
    report: OpsPolicyDigestReport,
) -> list[dict[str, Any]]:
    if not bool(getattr(report, "auto_delivered", False)):
        return []
    message_types = _hub._normalize_ops_policy_digest_message_types(getattr(report, "delivery_message_types", []) or [])
    delivery_site_ids = list(getattr(report, "delivery_site_ids", []) or [])
    delivery_site_names = list(getattr(report, "delivery_site_names", []) or [])
    site_name_map = {
        str(item.site_id or ""): str(item.site_name or item.site_id or "")
        for item in _list_policy_registry_sites(project_root=root, enabled_only=False)
    }
    delivery_sites = [
        (
            site_id,
            delivery_site_names[index]
            if index < len(delivery_site_names)
            else site_name_map.get(str(site_id or ""), ""),
        )
        for index, site_id in enumerate(delivery_site_ids)
    ]
    for site_id, site_name in delivery_sites:
        if site_id and site_name:
            site_name_map[str(site_id)] = str(site_name)

    start_at = _hub._parse_time(str(getattr(report, "start_at", "") or "")) or datetime.min
    end_at = _hub._parse_time(str(getattr(report, "end_at", "") or "")) or datetime.max
    period_days = max((end_at.date() - start_at.date()).days + 1, 1)
    previous_start = start_at - _hub.timedelta(days=period_days)
    previous_end = start_at - _hub.timedelta(seconds=1)
    history_runs = [
        item
        for item in _list_policy_orchestration_runs(project_root=root, limit=3000)
        if _hub._time_in_window(item.executed_at, previous_start, end_at)
    ]
    history_rollbacks = [
        item
        for item in _list_policy_rollbacks(project_root=root, limit=2000)
        if _hub._time_in_window(item.rolled_back_at, previous_start, end_at)
    ]
    current_runs = [item for item in history_runs if _hub._time_in_window(item.executed_at, start_at, end_at)]
    current_rollbacks = [item for item in history_rollbacks if _hub._time_in_window(item.rolled_back_at, start_at, end_at)]
    previous_runs = [item for item in history_runs if _hub._time_in_window(item.executed_at, previous_start, previous_end)]
    previous_rollbacks = [item for item in history_rollbacks if _hub._time_in_window(item.rolled_back_at, previous_start, previous_end)]

    def scope_runs(rows: list[OpsPolicyExecutionRecord], site_id: str) -> list[OpsPolicyExecutionRecord]:
        if not site_id:
            return list(rows)
        fallback_name = site_name_map.get(site_id, site_id)
        return [
            item
            for item in rows
            if str(item.site_id or "") == site_id or (not str(item.site_id or "") and str(item.site_name or "") == fallback_name)
        ]

    def scope_rollbacks(rows: list[OpsPolicyRollbackRecord], runs: list[OpsPolicyExecutionRecord]) -> list[OpsPolicyRollbackRecord]:
        execution_ids = {str(item.execution_id or "") for item in runs if str(item.execution_id or "").strip()}
        return [item for item in rows if str(item.execution_id or "") in execution_ids]

    scopes = delivery_sites if delivery_sites else [("", "")]
    payloads: list[dict[str, Any]] = []
    delivered_at = str(getattr(report, "delivered_at", "") or getattr(report, "generated_at", "") or _hub._now_text())
    for site_id, site_name in scopes:
        resolved_name = str(site_name or site_name_map.get(str(site_id or ""), "") or "")
        scoped_runs = scope_runs(current_runs, str(site_id or ""))
        scoped_rollbacks = scope_rollbacks(current_rollbacks, scoped_runs)
        scoped_previous_runs = scope_runs(previous_runs, str(site_id or ""))
        scoped_previous_rollbacks = scope_rollbacks(previous_rollbacks, scoped_previous_runs)
        metrics = _ops_policy_action_metrics(scoped_runs)
        previous_metrics = _ops_policy_action_metrics(scoped_previous_runs)
        risk_reduction = _ops_policy_estimated_risk_reduction(
            scoped_runs,
            metrics,
            rollback_count=len(scoped_rollbacks),
        )
        previous_risk_reduction = _ops_policy_estimated_risk_reduction(
            scoped_previous_runs,
            previous_metrics,
            rollback_count=len(scoped_previous_rollbacks),
        )
        high_risk_count = sum(1 for item in scoped_runs if str(item.severity or "") == "高")
        high_risk_sites = sorted(
            {
                str(item.site_name or item.site_id or "全局")
                for item in scoped_runs
                if str(item.severity or "") == "高"
            }
        )
        scope_suffix = f" / {resolved_name}" if resolved_name else ""
        base_tags = [
            "策略报告",
            str(getattr(report, "period_label", "") or ""),
            "自动投递",
            *([resolved_name] if resolved_name else []),
        ]
        template_id = str(getattr(report, "delivery_template_id", "") or "")
        template_name = str(getattr(report, "delivery_template_name", "") or "")
        if template_id:
            base_tags.append(f"模板:{template_id}")
        if template_name:
            base_tags.append(template_name)
        for message_type in message_types:
            label = _hub._OPS_POLICY_DIGEST_MESSAGE_TYPE_LABELS.get(message_type, message_type)
            source_id = (
                str(report.report_id)
                if message_type == "overview" and not site_id
                else f"{report.report_id}:{message_type}:{site_id or 'global'}"
            )
            if message_type == "high_risk":
                focus = "、".join(high_risk_sites[:3]) if high_risk_sites else (resolved_name or "全局")
                summary = (
                    f"高风险命中 {high_risk_count} 次，涉及 "
                    f"{max(len(high_risk_sites), 1 if resolved_name else 0)} 个站点；重点关注 {focus}。"
                )
                suggestions = list(getattr(report, "suggestions", []) or [])[:3]
                severity = "高" if high_risk_count > 0 else "中"
            elif message_type == "benefit":
                manual_delta = int(metrics["estimated_manual_minutes_saved"]) - int(previous_metrics["estimated_manual_minutes_saved"])
                risk_delta = round(risk_reduction - previous_risk_reduction, 1)
                summary = (
                    f"本期预计节省人工 {int(metrics['estimated_manual_minutes_saved'])} 分钟，"
                    f"较上周期{'+' if manual_delta >= 0 else ''}{manual_delta} 分钟；"
                    f"风险下降 {risk_reduction:.1f} 分，"
                    f"较上周期{'+' if risk_delta >= 0 else ''}{risk_delta:.1f} 分。"
                )
                suggestions = [
                    f"执行策略 {len(scoped_runs)} 次，回滚 {len(scoped_rollbacks)} 次。",
                    f"失败动作 {metrics['failed_action_count']} 项，建议优先排查外部依赖和权限。",
                ]
                severity = "中"
            else:
                summary = (
                    f"执行策略 {len(scoped_runs)} 次，高风险 {high_risk_count} 次，"
                    f"预计节省人工 {int(metrics['estimated_manual_minutes_saved'])} 分钟。"
                )
                if not scoped_runs:
                    summary = "本周期暂无策略命中，但自动投递链路保持正常。"
                suggestions = list(getattr(report, "summary_items", []) or [])[:3]
                severity = "中"
            payloads.append(
                {
                    "source_type": "策略命中报告",
                    "source_id": source_id,
                    "created_at": delivered_at,
                    "title": f"{getattr(report, 'period_label', '')} {label}{scope_suffix}",
                    "summary": summary,
                    "severity": severity,
                    "target_page": "ops_policy_orchestration",
                    "site_id": str(site_id or ""),
                    "site_name": resolved_name,
                    "reference_path": str(getattr(report, "markdown_path", "") or ""),
                    "tags": [*base_tags, label],
                    "suggestions": [item for item in suggestions if str(item or "").strip()],
                }
            )
    return payloads


def _write_ops_policy_approval_report(root: Path, approval: OpsPolicyApprovalRecord) -> Path:
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration" / "approvals"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{approval.approval_id}.md"
    lines = [
        "# 策略审批单",
        "",
        f"- 审批单号：{approval.approval_id}",
        f"- 创建时间：{approval.created_at}",
        f"- 更新时间：{approval.updated_at}",
        f"- 关联预演：{approval.preview_id}",
        f"- 策略：{approval.rule_name}",
        f"- 站点：{approval.site_name or '全局'}",
        f"- 状态：{approval.status}",
        f"- 备注：{approval.note or '无'}",
        f"- 结论：{approval.conclusion or '待补充'}",
        f"- 预演报告：{approval.preview_path or '-'}",
        f"- 执行报告：{approval.execution_report_path or '-'}",
    ]
    if approval.action_preview:
        lines.extend(["", "## 预演动作", *[f"- {item}" for item in approval.action_preview]])
    if approval.blockers:
        lines.extend(["", "## 阻断项", *[f"- {item}" for item in approval.blockers]])
    if approval.execution_summary:
        lines.extend(["", "## 执行留痕", f"- {approval.execution_summary}"])
        if approval.execution_id:
            lines.append(f"- 执行记录：{approval.execution_id}")
        if approval.executed_at:
            lines.append(f"- 执行时间：{approval.executed_at}")
    if approval.rejection_reason:
        lines.extend(["", "## 驳回原因", f"- {approval.rejection_reason}"])
    if approval.decision_log:
        lines.extend(["", "## 审批留痕", *[f"- {item}" for item in approval.decision_log]])
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path
