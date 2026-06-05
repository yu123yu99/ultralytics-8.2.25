"""Config impact helpers for ops governance."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsConfigChangeApprovalRecord,
    OpsConfigImpactReport,
)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _estimate_ops_config_change_impact_impl(
    *,
    project_root: str | Path | None = None,
    change_type: str = "model_default_switch",
    target: str = "",
    model_path: str | Path | None = None,
    camera_id: str = "",
    site_id: str = "",
    rule_id: str = "",
    persist: bool = True,
) -> OpsConfigImpactReport:
    root = _hub._get_project_root(project_root)
    change_key = str(change_type or "").strip()
    target_text = str(target or model_path or camera_id or site_id or rule_id or "").strip()
    sites = _hub.list_multi_site_registry_sites(project_root=root, enabled_only=False)
    cameras = _hub.list_camera_inference_policies(project_root=root)
    rules = _hub.list_ops_policy_rules(project_root=root, enabled_only=False)
    schedules = _hub.list_ops_policy_schedules(project_root=root)
    digest_schedules = _hub.list_ops_policy_digest_schedules(project_root=root)
    reports = _hub.list_validation_report_records(project_root=root, limit=200)
    tickets = _hub.list_alert_tickets(project_root=root)
    backups = _hub.list_site_backup_records(project_root=root)
    rows: list[dict[str, Any]] = []

    def add(kind: str, name: str, impact: str, risk: str = "低", reference: str = "") -> None:
        rows.append({"对象类型": kind, "对象名称": name, "影响说明": impact, "风险": risk, "引用": reference})

    normalized_model = _hub._normalize_path_text(model_path or target_text)
    if change_key in {"model_default_switch", "model_publish", "模型默认切换", "模型发布"}:
        for site in sites:
            add("站点", site.site_name or site.site_id, "默认模型变化后，该站点同步中心可能需要对比并同步模型。", "中", site.project_root)
        for policy in cameras:
            if not str(policy.model_path or "").strip() or _hub._normalize_path_text(policy.model_path) == normalized_model:
                add("摄像头", policy.camera_label or policy.camera_id, "摄像头可能沿用全局默认模型或与目标模型一致。", "中", policy.model_path)
        matched_reports = [item for item in reports if not normalized_model or _hub._normalize_path_text(item.model_path) == normalized_model]
        for item in matched_reports[:12]:
            add("验证报告", item.title, f"可作为变更前验证依据，数据集：{item.dataset_path or '-'}。", "低", item.markdown_path)
        if not matched_reports:
            add("验证报告", "缺少验证报告", "目标模型没有匹配验证报告，切换前建议先验证。", "高", "")
        if not backups:
            add("站点备份", "缺少备份", "当前没有站点备份，模型相关变更前建议先生成备份。", "高", "")
    elif change_key in {"camera_policy", "camera_strategy", "摄像头策略"}:
        selected = [item for item in cameras if not camera_id or item.camera_id == camera_id]
        for policy in selected:
            add("摄像头", policy.camera_label or policy.camera_id, "策略变化会影响实时检测阈值、ROI、告警触发和复盘统计。", "中", policy.model_path)
            related_tickets = [item for item in tickets if item.camera_id == policy.camera_id]
            if related_tickets:
                add("告警工单", f"{policy.camera_label or policy.camera_id}历史工单", f"历史工单 {len(related_tickets)} 个，可用于回放验证策略变化。", "中", policy.camera_id)
        if not selected:
            add("摄像头", camera_id or "未选择", "未找到匹配摄像头策略。", "高", "")
    elif change_key in {"alert_rule", "告警规则"}:
        for policy in cameras:
            if not target_text or target_text in str(policy.alert_rule or ""):
                add("摄像头", policy.camera_label or policy.camera_id, f"绑定告警规则：{policy.alert_rule or '未绑定'}。", "中", policy.camera_id)
        for rule in rules:
            if not target_text or target_text in " ".join(rule.actions or []) or target_text in rule.name:
                add("策略编排", rule.name, "告警规则变化可能改变策略命中信号数量。", "中", rule.rule_id)
    elif change_key in {"sync_policy", "同步策略"}:
        for site in sites:
            add("站点", site.site_name or site.site_id, "同步策略变化会影响模型、摄像头策略和告警规则分发。", "中", site.project_root)
        for item in schedules:
            add("策略排程", item.schedule_id, "自动策略排程可能在同步暂停/恢复后改变执行结果。", "中", item.next_run_at)
    else:
        for item in [*schedules, *digest_schedules]:
            add("排程", getattr(item, "schedule_id", "未命名排程"), "配置变化可能影响排程产物和消息投递。", "提醒", getattr(item, "next_run_at", ""))

    affected_sites = len([item for item in rows if item["对象类型"] == "站点"])
    affected_cameras = len([item for item in rows if item["对象类型"] == "摄像头"])
    affected_rules = len([item for item in rows if item["对象类型"] == "策略编排"])
    affected_schedules = len([item for item in rows if item["对象类型"] in {"策略排程", "排程"}])
    affected_reports = len([item for item in rows if "报告" in item["对象类型"]])
    high_count = sum(1 for item in rows if item["风险"] == "高")
    medium_count = sum(1 for item in rows if item["风险"] == "中")
    risk_level = "高" if high_count else ("中" if medium_count >= 3 else ("提醒" if medium_count else "低"))
    suggestions: list[str] = []
    if high_count:
        suggestions.append("存在高风险影响项，建议先补齐验证报告、备份或摄像头配置后再变更。")
    if affected_cameras:
        suggestions.append("涉及摄像头策略时，建议先用告警回放验证误报/漏报变化。")
    if affected_sites:
        suggestions.append("涉及多站点时，建议先选择一个站点灰度验证，再批量同步。")
    if not suggestions:
        suggestions.append("当前影响范围较小，可按常规变更流程执行并保留操作留痕。")
    report_id = f"ops_config_impact_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "config_impact"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    summary = f"预计影响站点 {affected_sites} 个、摄像头 {affected_cameras} 路、策略 {affected_rules} 条、排程 {affected_schedules} 个、报告 {affected_reports} 份。"
    lines = [
        "# 配置变更影响预估",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 变更类型：{change_key}",
        f"- 目标：{target_text or '-'}",
        f"- 风险级别：{risk_level}",
        f"- 摘要：{summary}",
        "",
        "## 影响对象",
    ]
    lines.extend([f"- {item['对象类型']} | {item['对象名称']} | {item['影响说明']} | 风险：{item['风险']}" for item in rows] or ["- 暂无明显影响对象。"])
    lines.extend(["", "## 建议", *[f"- {item}" for item in suggestions]])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsConfigImpactReport(
        report_id=report_id,
        generated_at=_hub._now_text(),
        change_type=change_key,
        target=target_text,
        affected_sites=affected_sites,
        affected_cameras=affected_cameras,
        affected_rules=affected_rules,
        affected_schedules=affected_schedules,
        affected_reports=affected_reports,
        risk_level=risk_level,
        summary=summary,
        suggestions=suggestions,
        rows=rows,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(record))
    if persist:
        index_rows = _hub._read_list_payload(_hub._ops_governance_path(root), "config_impact_reports")
        index_rows.insert(0, asdict(record))
        _hub._write_list_payload(_hub._ops_governance_path(root), "config_impact_reports", index_rows[:120])
    return record


def _list_ops_config_impact_reports_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsConfigImpactReport]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "config_impact_reports",
        OpsConfigImpactReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _create_ops_config_change_approval_from_impact_impl(
    impact_report_id: str = "",
    *,
    project_root: str | Path | None = None,
    change_type: str = "model_default_switch",
    target: str = "",
    note: str = "",
) -> OpsConfigChangeApprovalRecord:
    root = _hub._get_project_root(project_root)
    impact = None
    if impact_report_id:
        impact = next((item for item in _list_ops_config_impact_reports_impl(project_root=root) if item.report_id == impact_report_id), None)
    if impact is None:
        impact = _estimate_ops_config_change_impact_impl(project_root=root, change_type=change_type, target=target)
    approval_id = f"ops_config_approval_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    approval_dir = _hub._ops_center_dir(root) / "governance" / "config_approvals"
    approval_dir.mkdir(parents=True, exist_ok=True)
    decision = f"{_hub._now_text()} 创建审批单，来源影响预估 {impact.report_id}。"
    sla_hours = 8 if impact.risk_level == "高" else (24 if impact.risk_level == "中" else 48)
    due_at = _hub._now_text(datetime.now() + timedelta(hours=sla_hours))
    record = OpsConfigChangeApprovalRecord(
        approval_id=approval_id,
        created_at=_hub._now_text(),
        updated_at=_hub._now_text(),
        impact_report_id=impact.report_id,
        change_type=impact.change_type,
        target=impact.target,
        risk_level=impact.risk_level,
        status="待审批",
        preview_summary=impact.summary,
        markdown_path=str(approval_dir / f"{approval_id}.md"),
        json_path=str(approval_dir / f"{approval_id}.json"),
        note=note,
        decision_log=[decision],
        suggestions=[
            "审批前请确认是否已有验证报告、站点备份和回滚预案。",
            "执行后建议立即生成上线复盘，观察指标是否符合预期。",
        ],
        due_at=due_at,
        sla_hours=sla_hours,
    )
    return _hub._write_ops_config_change_approval_record(root, record)
