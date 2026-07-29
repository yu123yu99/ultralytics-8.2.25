"""Conflict detection for ops policy delivery."""

from __future__ import annotations

from yolov8.utils.ops_policy_delivery_common import (
    OpsPolicyConflictIssue,
    OpsPolicyDigestDeliveryTemplate,
    OpsPolicyRule,
    Path,
    _hub,
    _list_ops_policy_digest_delivery_templates_impl,
    _list_ops_policy_rules_impl,
    _list_policy_camera_inference_policies,
    _list_policy_registry_groups,
    _list_policy_registry_sites,
)
from yolov8.utils.ops_policy_delivery_digest_schedule import _list_ops_policy_digest_schedules_impl


def _detect_ops_policy_conflicts_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyConflictIssue]:
    root = _hub._get_project_root(project_root)
    detected_at = _hub._now_text()
    issues: list[OpsPolicyConflictIssue] = []

    def add_issue(severity: str, category: str, target: str, summary: str, suggestions: list[str], related_ids: list[str]) -> None:
        issue_id = f"ops_policy_conflict_{_hub._sha1_text('|'.join([category, target, summary, *related_ids]))[:12]}"
        issues.append(
            OpsPolicyConflictIssue(
                issue_id=issue_id,
                detected_at=detected_at,
                severity=severity,
                category=category,
                target=target,
                summary=summary,
                suggestions=suggestions,
                related_ids=related_ids,
            )
        )

    rule_groups: dict[tuple, list[OpsPolicyRule]] = {}
    for rule in _list_ops_policy_rules_impl(project_root=root, enabled_only=True):
        signature = (
            tuple(sorted(str(item) for item in (rule.signal_sources or []) if str(item).strip())),
            tuple(sorted(str(item) for item in (rule.actions or []) if str(item).strip())),
            int(rule.min_signal_count or 0),
            int(rule.min_priority or 0),
        )
        rule_groups.setdefault(signature, []).append(rule)
    for rows in rule_groups.values():
        if len(rows) <= 1:
            continue
        add_issue(
            "中",
            "策略重复触发",
            "、".join(item.name for item in rows[:3]),
            f"{len(rows)} 条启用策略的信号源、阈值和动作高度一致，可能重复生成巡检或工单。",
            ["保留一条主策略，其他策略改为预演或提高阈值。"],
            [item.rule_id for item in rows],
        )

    camera_policies = _list_policy_camera_inference_policies(project_root=root)
    camera_seen: dict[str, int] = {}
    for policy in camera_policies:
        camera_seen[policy.camera_id] = camera_seen.get(policy.camera_id, 0) + 1
        if policy.enabled and not str(policy.alert_rule or "").strip():
            add_issue(
                "提醒",
                "摄像头策略缺少告警规则",
                policy.camera_label or policy.camera_id,
                "该摄像头已启用推理策略，但没有绑定告警规则，可能导致检测结果无法进入处置闭环。",
                ["补齐告警规则，或明确标记该摄像头只做观察不告警。"],
                [policy.camera_id],
            )
        if policy.enabled and float(policy.confidence or 0) < 0.1:
            add_issue(
                "中",
                "摄像头策略阈值过低",
                policy.camera_label or policy.camera_id,
                "置信度低于 0.10，容易放大误报并触发策略编排连锁动作。",
                ["建议先通过告警回放验证阈值，再进入生产启用。"],
                [policy.camera_id],
            )
    for camera_id, count in camera_seen.items():
        if count > 1:
            add_issue(
                "中",
                "摄像头策略重复",
                camera_id,
                f"同一摄像头存在 {count} 条策略记录，可能造成配置覆盖或展示混乱。",
                ["只保留最新策略，或合并 ROI、模型和告警规则。"],
                [camera_id],
            )

    for site in _list_policy_registry_sites(project_root=root, enabled_only=False):
        if site.enabled and _hub._OPS_POLICY_SYNC_PAUSE_MARKER in str(site.note or ""):
            add_issue(
                "高",
                "同步暂停未闭环",
                site.site_name or site.site_id,
                "该站点仍处于策略编排暂停同步状态，可能阻止后续模型或配置同步。",
                ["确认风险解除后，在策略编排页或策略运营中心执行一键恢复。"],
                [site.site_id],
            )

    template_groups: dict[tuple, list[OpsPolicyDigestDeliveryTemplate]] = {}
    for template in _list_ops_policy_digest_delivery_templates_impl(project_root=root, include_builtin=True, enabled_only=True):
        signature = (
            template.delivery_scope,
            template.site_group,
            tuple(sorted(template.delivery_site_ids or [])),
            tuple(sorted(template.delivery_message_types or [])),
        )
        template_groups.setdefault(signature, []).append(template)
    for rows in template_groups.values():
        if len(rows) <= 1:
            continue
        add_issue(
            "提醒",
            "投递模板重复",
            "、".join(item.name for item in rows[:3]),
            f"{len(rows)} 个启用模板的站点范围和消息类型相同，可能造成报告投递重复。",
            ["保留命名最清晰的一份模板，其他模板禁用或删除。"],
            [item.template_id for item in rows],
        )

    groups = set(_list_policy_registry_groups(project_root=root, enabled_only=False))
    for schedule in _list_ops_policy_digest_schedules_impl(project_root=root):
        if not schedule.enabled:
            continue
        if schedule.auto_deliver and not schedule.delivery_message_types and not schedule.delivery_template_id:
            add_issue(
                "中",
                "投递排程缺少消息类型",
                schedule.schedule_id,
                "该策略日报/周报排程启用了自动投递，但没有消息类型或模板。",
                ["选择投递模板，或至少勾选总览、高风险摘要、收益变化中的一类。"],
                [schedule.schedule_id],
            )
        if schedule.delivery_site_group and schedule.delivery_site_group not in groups:
            add_issue(
                "中",
                "投递排程站点组不存在",
                schedule.schedule_id,
                f"排程绑定的站点组“{schedule.delivery_site_group}”当前不存在或已被清空。",
                ["重新选择站点组，或改为指定站点投递。"],
                [schedule.schedule_id],
            )

    return sorted(issues, key=lambda item: {"高": 0, "中": 1, "提醒": 2}.get(item.severity, 3))


__all__ = ["_detect_ops_policy_conflicts_impl"]
