"""Detail formatting helpers for the ops policy orchestration page."""

from __future__ import annotations


__all__ = [
    "value",
    "format_digest_delivery_scope",
    "format_digest_template",
    "format_digest_message_types",
    "build_policy_detail_text",
]


def value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_digest_delivery_scope(record) -> str:
    site_group = str(value(record, "delivery_site_group", "") or "").strip()
    names = [str(item).strip() for item in list(value(record, "delivery_site_names", []) or []) if str(item).strip()]
    ids = [str(item).strip() for item in list(value(record, "delivery_site_ids", []) or []) if str(item).strip()]
    values = names or ids
    if site_group:
        preview = "、".join(values[:2])
        suffix = f"：{preview} 等" if len(values) > 2 else (f"：{preview}" if preview else "")
        return f"站点组 {site_group}{suffix}"
    if not values:
        return "全部站点"
    preview = "、".join(values[:2])
    return f"{preview} 等" if len(values) > 2 else preview

def format_digest_template(record) -> str:
    return str(value(record, "delivery_template_name", "") or "").strip() or "手动配置"

def format_digest_message_types(record) -> str:
    label_map = {
        "overview": "总览",
        "high_risk": "高风险摘要",
        "benefit": "收益变化",
    }
    values = [
        label_map.get(str(item or "").strip(), str(item or "").strip())
        for item in list(value(record, "delivery_message_types", []) or [])
        if str(item or "").strip()
    ]
    return "、".join(values) if values else "总览"



def build_policy_detail_text(
    *,
    rule=None,
    record=None,
    schedule=None,
    digest_schedule=None,
    simulation=None,
    approval_preview=None,
    approval=None,
    digest=None,
    rollback=None,
    rule_leaderboard=None,
    site_leaderboard=None,
    impact=None,
    active_source: str = "",
    flow_snapshot=None,
    trend=None,
    last_open_path: str = "",
) -> tuple[str, str]:
    lines = [
        "运维自动策略编排说明：",
        "- 这不是替代已有健康预测、上线观察或收件箱，而是在它们之上做组合判断。",
        "- 默认规则要求至少 2 类信号命中，或同一站点健康预测连续命中 2 次。",
        "- 暂停站点同步采用软暂停标记，不直接禁用站点生产状态。",
        "",
    ]
    if rule is not None and active_source in {
        "rule",
        "run",
        "schedule",
        "digest_schedule",
        "simulation",
        "approval_preview",
        "approval",
        "digest",
        "rollback",
        "impact",
        "trend",
        "leaderboard_rule",
        "leaderboard_site",
    }:
        lines.extend(
            [
                "当前策略：",
                f"- 名称：{value(rule, 'name', '-')}",
                f"- 说明：{value(rule, 'description', '-')}",
                f"- 信号来源：{'、'.join(list(value(rule, 'signal_sources', []) or []))}",
                f"- 动作：{'、'.join(list(value(rule, 'actions', []) or []))}",
                f"- 冷却：{value(rule, 'cooldown_minutes', 0)} 分钟",
                "",
            ]
        )
    if flow_snapshot is not None and active_source in {
        "rule",
        "run",
        "schedule",
        "digest_schedule",
        "simulation",
        "approval_preview",
        "approval",
        "digest",
        "rollback",
        "impact",
        "trend",
        "leaderboard_rule",
        "leaderboard_site",
    }:
        lines.extend(
            [
                "流程预演：",
                f"- 摘要：{value(flow_snapshot, 'summary', '-')}",
            ]
        )
        for node in list(value(flow_snapshot, "nodes", []) or [])[:5]:
            lines.append(
                f"- {value(node, 'stage', '-')} / {value(node, 'title', '-')}：{value(node, 'status', '-')}"
            )
        for suggestion in list(value(flow_snapshot, "suggestions", []) or [])[:3]:
            lines.append(f"- 建议：{suggestion}")
        lines.append("")
    if record is not None and active_source == "run":
        last_open_path = str(value(record, "markdown_path", "") or last_open_path)
        lines.extend(
            [
                "当前执行记录：",
                f"- 时间：{value(record, 'executed_at', '-')}",
                f"- 策略：{value(record, 'rule_name', '-')}",
                f"- 站点：{value(record, 'site_name', '-') or '全局'}",
                f"- 状态：{value(record, 'status', '-')}",
                f"- 摘要：{value(record, 'summary', '-')}",
                f"- 报告：{value(record, 'markdown_path', '-')}",
                "",
                "命中信号：",
            ]
        )
        for item in list(value(record, "matched_sources", []) or [])[:8]:
            lines.append(f"- {item.get('source_type', '-')} / {item.get('title', '-')} / {item.get('summary', '-')}")
        lines.extend(["", "执行动作："])
        for item in list(value(record, "actions", []) or [])[:10]:
            lines.append(f"- {item.get('name', '-')}：{item.get('status', '-')}，{item.get('detail', '')}")
    if schedule is not None and active_source == "schedule":
        lines.extend(
            [
                "",
                "当前排程：",
                f"- 标识：{value(schedule, 'schedule_id', '-')}",
                f"- 模式：{'预演' if bool(value(schedule, 'dry_run', False)) else '执行'}",
                f"- 间隔：{value(schedule, 'interval_minutes', 0)} 分钟",
                f"- 重试：{value(schedule, 'retry_count', 0)}/{value(schedule, 'max_retries', 0)}，退避 {value(schedule, 'backoff_minutes', 0)} 分钟",
                f"- 下次运行：{value(schedule, 'next_run_at', '-')}",
                f"- 最近状态：{value(schedule, 'last_status', '-')}",
            ]
        )
        last_error = str(value(schedule, "last_error", "") or "")
        if last_error:
            lines.append(f"- 最近错误：{last_error}")
    if digest_schedule is not None and active_source == "digest_schedule":
        weekday_labels = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
        weekday_text = weekday_labels[max(0, min(int(value(digest_schedule, "weekday", 0) or 0), 6))]
        lines.extend(
            [
                "",
                "当前报告排程：",
                f"- 标识：{value(digest_schedule, 'schedule_id', '-')}",
                f"- 周期：{'日报' if value(digest_schedule, 'period_type', '') == 'daily' else '周报'}",
                f"- 计划时间：{weekday_text if value(digest_schedule, 'period_type', '') == 'weekly' else '每日'} {int(value(digest_schedule, 'hour', 9) or 9):02d}:{int(value(digest_schedule, 'minute', 0) or 0):02d}",
                f"- 自动投递：{'是' if bool(value(digest_schedule, 'auto_deliver', False)) else '否'}",
                f"- 投递模板：{format_digest_template(digest_schedule)}",
                f"- 投递站点：{format_digest_delivery_scope(digest_schedule)}",
                f"- 消息类型：{format_digest_message_types(digest_schedule)}",
                f"- 下次运行：{value(digest_schedule, 'next_run_at', '-')}",
                f"- 最近状态：{value(digest_schedule, 'last_status', '-')}",
                f"- 上次投递：{value(digest_schedule, 'last_delivery_status', '-')}",
            ]
        )
    if simulation is not None and active_source == "simulation":
        lines.extend(
            [
                "",
                "当前模拟：",
                f"- 策略：{value(simulation, 'rule_name', '-')}",
                f"- 站点：{value(simulation, 'site_name', '-') or '全局'}",
                f"- 结果：{'冷却中' if bool(value(simulation, 'cooldown_blocked', False)) else ('会触发' if bool(value(simulation, 'would_trigger', False)) else '不触发')}",
                f"- 摘要：{value(simulation, 'summary', '-')}",
            ]
        )
    if approval_preview is not None and active_source == "approval_preview":
        last_open_path = str(value(approval_preview, "markdown_path", "") or last_open_path)
        blockers = list(value(approval_preview, "blockers", []) or [])
        lines.extend(
            [
                "",
                "审批前预演：",
                f"- 策略：{value(approval_preview, 'rule_name', '-')}",
                f"- 站点：{value(approval_preview, 'site_name', '-') or '全局'}",
                f"- 建议审批：{'是' if bool(value(approval_preview, 'approval_required', False)) else '否'}",
                f"- 阻断项：{'；'.join(blockers) if blockers else '无'}",
                f"- 报告：{value(approval_preview, 'markdown_path', '-')}",
            ]
        )
    if approval is not None and active_source == "approval":
        last_open_path = str(value(approval, "report_path", "") or last_open_path)
        lines.extend(
            [
                "",
                "策略审批单：",
                f"- 策略：{value(approval, 'rule_name', '-')}",
                f"- 站点：{value(approval, 'site_name', '-') or '全局'}",
                f"- 状态：{value(approval, 'status', '-')}",
                f"- 备注：{value(approval, 'note', '-') or '无'}",
                f"- 结论：{value(approval, 'conclusion', '-') or '待补充'}",
                f"- 执行留痕：{value(approval, 'execution_summary', '-') or '尚未执行'}",
                f"- 报告：{value(approval, 'report_path', '-')}",
            ]
        )
        for item in list(value(approval, "decision_log", []) or [])[:5]:
            lines.append(f"- 留痕：{item}")
    if digest is not None and active_source == "digest":
        last_open_path = str(value(digest, "markdown_path", "") or last_open_path)
        lines.extend(
            [
                "",
                "策略命中报告：",
                f"- 周期：{'日报' if value(digest, 'period_type', '') == 'daily' else '周报'}",
                f"- 生成时间：{value(digest, 'generated_at', '-')}",
                f"- 命中：{value(digest, 'total_runs', 0)} 次，高风险 {value(digest, 'high_risk_count', 0)} 次",
                f"- 节省人工：{value(digest, 'estimated_manual_minutes_saved', 0)} 分钟",
                f"- 投递模板：{format_digest_template(digest)}",
                f"- 投递站点：{format_digest_delivery_scope(digest)}",
                f"- 消息类型：{format_digest_message_types(digest)}",
                f"- 已投递消息：{value(digest, 'delivered_message_count', 0)} 条",
                f"- 报告：{value(digest, 'markdown_path', '-')}",
            ]
        )
        for item in list(value(digest, "summary_items", []) or [])[:3]:
            lines.append(f"- 摘要：{item}")
    if rollback is not None and active_source == "rollback":
        lines.extend(
            [
                "",
                "当前回滚记录：",
                f"- 时间：{value(rollback, 'rolled_back_at', '-')}",
                f"- 类型：{value(rollback, 'rollback_type', '-')}",
                f"- 状态：{value(rollback, 'status', '-')}",
                f"- 摘要：{value(rollback, 'summary', '-')}",
            ]
        )
    if trend is not None and active_source in {
        "trend",
        "run",
        "schedule",
        "digest_schedule",
        "simulation",
        "approval_preview",
        "approval",
        "digest",
        "rollback",
        "impact",
        "leaderboard_rule",
        "leaderboard_site",
    }:
        lines.extend(
            [
                "",
                "趋势建议：",
                *[f"- {item}" for item in list(value(trend, "suggestions", []) or [])[:5]],
            ]
        )
    if rule_leaderboard is not None and active_source == "leaderboard_rule":
        lines.extend(
            [
                "",
                "策略效果排行榜：",
                f"- 策略：{value(rule_leaderboard, 'scope_name', '-')}",
                f"- 命中率：{float(value(rule_leaderboard, 'hit_rate', 0.0) or 0.0):.1f}%（近 30 天命中占比）",
                f"- 失败率：{float(value(rule_leaderboard, 'failure_rate', 0.0) or 0.0):.1f}%",
                f"- 近 7 天收益：{int(value(rule_leaderboard, 'estimated_manual_minutes_saved_7d', 0) or 0)} 分钟",
                f"- 近 30 天收益：{int(value(rule_leaderboard, 'estimated_manual_minutes_saved_30d', 0) or 0)} 分钟",
                f"- 较上一周期变化：{int(value(rule_leaderboard, 'manual_minutes_delta', 0) or 0):+d} 分钟",
                f"- 近 7 天命中率：{float(value(rule_leaderboard, 'hit_rate_7d', 0.0) or 0.0):.1f}%，较上一周期 {float(value(rule_leaderboard, 'hit_rate_delta', 0.0) or 0.0):+.1f}%",
                f"- 近 7 天失败率：{float(value(rule_leaderboard, 'failure_rate_7d', 0.0) or 0.0):.1f}%，较上一周期 {float(value(rule_leaderboard, 'failure_rate_delta', 0.0) or 0.0):+.1f}%",
                f"- 触发回滚：{value(rule_leaderboard, 'rollback_count_30d', value(rule_leaderboard, 'rollback_count', 0))} 次",
                f"- 高风险处理：{value(rule_leaderboard, 'high_risk_count', 0)} 次",
                f"- 最近命中：{value(rule_leaderboard, 'last_run_at', '-')}",
            ]
        )
    if site_leaderboard is not None and active_source == "leaderboard_site":
        lines.extend(
            [
                "",
                "站点效果排行榜：",
                f"- 站点：{value(site_leaderboard, 'scope_name', '-')}",
                f"- 命中率：{float(value(site_leaderboard, 'hit_rate', 0.0) or 0.0):.1f}%（近 30 天命中占比）",
                f"- 失败率：{float(value(site_leaderboard, 'failure_rate', 0.0) or 0.0):.1f}%",
                f"- 近 7 天收益：{int(value(site_leaderboard, 'estimated_manual_minutes_saved_7d', 0) or 0)} 分钟",
                f"- 近 30 天收益：{int(value(site_leaderboard, 'estimated_manual_minutes_saved_30d', 0) or 0)} 分钟",
                f"- 较上一周期变化：{int(value(site_leaderboard, 'manual_minutes_delta', 0) or 0):+d} 分钟",
                f"- 近 7 天命中率：{float(value(site_leaderboard, 'hit_rate_7d', 0.0) or 0.0):.1f}%，较上一周期 {float(value(site_leaderboard, 'hit_rate_delta', 0.0) or 0.0):+.1f}%",
                f"- 近 7 天失败率：{float(value(site_leaderboard, 'failure_rate_7d', 0.0) or 0.0):.1f}%，较上一周期 {float(value(site_leaderboard, 'failure_rate_delta', 0.0) or 0.0):+.1f}%",
                f"- 触发回滚：{value(site_leaderboard, 'rollback_count_30d', value(site_leaderboard, 'rollback_count', 0))} 次",
                f"- 高风险处理：{value(site_leaderboard, 'high_risk_count', 0)} 次",
                f"- 最近命中：{value(site_leaderboard, 'last_run_at', '-')}",
            ]
        )
    if impact is not None and active_source == "impact":
        last_open_path = str(value(impact, "markdown_path", "") or last_open_path)
        lines.extend(
            [
                "",
                "策略影响：",
                f"- 近 {value(impact, 'days', 30)} 天执行 {value(impact, 'executed_count', 0)} 次，处理高风险 {value(impact, 'high_risk_handled', 0)} 次。",
                f"- 估算节省人工 {value(impact, 'estimated_manual_minutes_saved', 0)} 分钟，风险压力下降 {value(impact, 'estimated_risk_reduction', 0.0)} 分。",
                f"- 报告：{value(impact, 'markdown_path', '-')}",
            ]
        )
    return "\n".join(lines), last_open_path
