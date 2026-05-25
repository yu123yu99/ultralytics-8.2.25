"""Detail text formatters for the ops governance center page."""

from __future__ import annotations

from typing import Any


__all__ = [
    'value',
    'format_inspection_detail',
    'format_health_detail',
    'format_cold_preview_detail',
    'format_trend_detail',
    'format_safety_preview_detail',
    'format_safety_execution_detail',
    'format_knowledge_detail',
    'format_root_cause_detail',
    'format_capacity_detail',
    'format_asset_detail',
    'format_investigation_detail',
    'format_receipt_detail',
    'format_capacity_followup_detail',
    'format_asset_diff_detail',
    'format_impact_detail',
    'format_approval_detail',
    'format_fix_run_detail',
    'format_action_record_detail',
    'format_review_detail',
]


def value(obj: Any, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_inspection_detail(item) -> str:
    return "\n".join(
        [
            "治理中心定时巡检与日报投递",
            f"时间：{value(item, 'generated_at')}",
            f"风险：{value(item, 'risk_level')}",
            f"状态：{value(item, 'status')}",
            f"报告编号：{value(item, 'report_id') or '-'}",
            f"摘要：{value(item, 'summary')}",
            f"消息编号：{value(item, 'inbox_message_id') or '-'}",
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_health_detail(item) -> str:
    return "\n".join(
        [
            "SQLite 索引健康自修复",
            f"时间：{value(item, 'generated_at')}",
            f"状态：{value(item, 'status')}",
            f"风险：{value(item, 'risk_level')}",
            f"慢查询：{value(item, 'slow_query_count', 0)}",
            f"同步失败：{value(item, 'failed_sync_count', 0)}",
            f"平均同步耗时：{float(value(item, 'avg_sync_duration_ms', 0.0)):.1f} ms",
            f"SQLite体积：{value(item, 'db_size_bytes', 0)} B",
            f"摘要：{value(item, 'summary')}",
            "建议动作：",
            *[f"- {text}" for text in (value(item, "recommended_actions", []) or [])],
        ]
    )

def format_cold_preview_detail(item) -> str:
    rows = list(value(item, "items", []) or [])
    return "\n".join(
        [
            "冷数据恢复向导",
            f"关键字：{value(item, 'keyword') or '-'}",
            f"月份：{value(item, 'month') or '-'}",
            f"命中文件：{value(item, 'item_count', 0)}",
            f"临时查看区：{value(item, 'restore_dir')}",
            f"摘要：{value(item, 'summary')}",
            "预览文件：",
            *[f"- {value(row, 'path', '-')}" for row in rows[:10]],
            "注意事项：",
            *[f"- {text}" for text in (value(item, "warnings", []) or [])],
        ]
    )

def format_trend_detail(item) -> str:
    points = list(value(item, "points", []) or [])
    return "\n".join(
        [
            "治理趋势图表",
            f"时间：{value(item, 'generated_at')}",
            f"周期：近 {value(item, 'days', 7)} 天",
            f"摘要：{value(item, 'summary')}",
            "趋势：",
            *[
                (
                    f"- {value(point, 'date')}：同步 {float(value(point, 'avg_sync_duration_ms', 0.0)):.1f} ms，"
                    f"慢查询 {value(point, 'slow_query_count', 0)}，同步失败 {value(point, 'failed_sync_count', 0)}，"
                    f"待审批 {value(point, 'pending_approval_count', 0)}"
                )
                for point in points
            ],
        ]
    )

def format_safety_preview_detail(item) -> str:
    return "\n".join(
        [
            "治理自动执行安全阀预演",
            f"动作：{value(item, 'title') or value(item, 'action_key')}",
            f"目标：{value(item, 'target') or '-'}",
            f"风险：{value(item, 'risk_level')} / {float(value(item, 'risk_score', 0.0)):.1f}",
            f"需要确认：{'是' if value(item, 'requires_confirmation', True) else '否'}",
            "影响范围：",
            *[f"- {value(row, '类型', '-')} / {value(row, '对象', '-')}：{value(row, '影响', '-')}" for row in (value(item, "impacted_items", []) or [])],
            "风险提示：",
            *[f"- {text}" for text in (value(item, "warnings", []) or [])],
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_safety_execution_detail(item) -> str:
    return "\n".join(
        [
            "治理自动执行安全阀留痕",
            f"动作：{value(item, 'title') or value(item, 'action_key')}",
            f"状态：{value(item, 'status')}",
            f"已确认：{'是' if value(item, 'confirmed', False) else '否'}",
            f"风险：{value(item, 'risk_level')} / {float(value(item, 'risk_score', 0.0)):.1f}",
            f"摘要：{value(item, 'summary')}",
            f"报告：{value(item, 'report_path') or value(item, 'markdown_path') or '-'}",
        ]
    )

def format_knowledge_detail(item) -> str:
    return "\n".join(
        [
            "运维知识库与修复手册",
            f"分类：{value(item, 'category')}",
            f"问题类型：{value(item, 'issue_type')}",
            f"标题：{value(item, 'title')}",
            "现象：",
            *[f"- {text}" for text in (value(item, "symptoms", []) or [])],
            "可能原因：",
            *[f"- {text}" for text in (value(item, "causes", []) or [])],
            "修复步骤：",
            *[f"- {text}" for text in (value(item, "steps", []) or [])],
        ]
    )

def format_root_cause_detail(item) -> str:
    return "\n".join(
        [
            "异常根因关系图",
            f"时间：{value(item, 'generated_at')}",
            f"风险：{value(item, 'risk_level')}",
            f"摘要：{value(item, 'summary')}",
            f"节点数：{len(value(item, 'nodes', []) or [])}",
            f"关系数：{len(value(item, 'edges', []) or [])}",
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_capacity_detail(item) -> str:
    return "\n".join(
        [
            "容量预测与保留策略推荐",
            f"时间：{value(item, 'generated_at')}",
            f"风险：{value(item, 'risk_level')}",
            f"当前体积：{value(item, 'total_bytes', 0)} B",
            f"日均增长：{value(item, 'avg_daily_growth_bytes', 0)} B",
            f"30天预测：{value(item, 'predicted_30d_bytes', 0)} B",
            f"推荐保留：{value(item, 'recommended_retention_days', 30)} 天",
            f"推荐维护时间：{value(item, 'recommended_maintenance_hour', 3)} 点",
            f"摘要：{value(item, 'summary')}",
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_asset_detail(item) -> str:
    return "\n".join(
        [
            "现场资产生命周期台账",
            f"类型：{value(item, 'asset_type')}",
            f"名称：{value(item, 'asset_name')}",
            f"状态：{value(item, 'status')}",
            f"版本：{value(item, 'version') or '-'}",
            f"来源：{value(item, 'source') or '-'}",
            f"关联：{'、'.join(value(item, 'relation_keys', []) or []) or '-'}",
            f"摘要：{value(item, 'summary')}",
        ]
    )

def format_investigation_detail(item) -> str:
    return "\n".join(
        [
            "根因图调查会话中心",
            f"调查单号：{value(item, 'investigation_id')}",
            f"标题：{value(item, 'title')}",
            f"状态：{value(item, 'status')}",
            f"关键词：{value(item, 'keyword') or '-'}",
            f"关联根因图：{value(item, 'graph_id') or '-'}",
            f"结论：{value(item, 'conclusion') or '-'}",
            f"备注：{value(item, 'note') or '-'}",
            f"报告：{value(item, 'markdown_path') or '-'}",
        ]
    )

def format_receipt_detail(item) -> str:
    return "\n".join(
        [
            "报告签收与回执中心",
            f"回执编号：{value(item, 'receipt_id')}",
            f"报告类型：{value(item, 'report_type')}",
            f"报告编号：{value(item, 'report_id')}",
            f"签收状态：{value(item, 'signoff_status')}",
            f"签收人：{value(item, 'signed_by') or '-'}",
            f"签收时间：{value(item, 'signed_at') or '-'}",
            f"已读次数：{value(item, 'read_count', 0)}",
            f"最后已读：{value(item, 'last_read_at') or '-'}",
            f"催办次数：{value(item, 'reminder_count', 0)}",
            f"最后催办：{value(item, 'last_reminded_at') or '-'}",
            f"摘要：{value(item, 'summary')}",
            f"备注：{value(item, 'note') or '-'}",
            f"报告路径：{value(item, 'report_path') or '-'}",
        ]
    )

def format_capacity_followup_detail(item) -> str:
    return "\n".join(
        [
            "容量预测自动联动",
            f"联动编号：{value(item, 'followup_id')}",
            f"动作：{value(item, 'action_type')}",
            f"标题：{value(item, 'title')}",
            f"级别：{value(item, 'severity')}",
            f"状态：{value(item, 'status')}",
            f"摘要：{value(item, 'summary')}",
            f"建议：{value(item, 'suggestion') or '-'}",
            f"关联报告：{value(item, 'reference_path') or '-'}",
        ]
    )

def format_asset_diff_detail(item) -> str:
    lines = [
        "资产生命周期差异对比",
        f"差异编号：{value(item, 'diff_id')}",
        f"当前快照：{value(item, 'current_snapshot_id')}",
        f"对比快照：{value(item, 'previous_snapshot_id')}",
        f"新增：{value(item, 'added_count', 0)}",
        f"变更：{value(item, 'changed_count', 0)}",
        f"移除：{value(item, 'removed_count', 0)}",
        f"摘要：{value(item, 'summary')}",
        "新增项：",
    ]
    lines.extend([f"- {value(row, 'asset_type', '-')} / {value(row, 'asset_name', '-')}" for row in (value(item, 'added_items', []) or [])[:8]] or ["- 无"])
    lines.append("变更项：")
    lines.extend([f"- {value(row, 'asset_type', '-')} / {value(row, 'asset_name', '-')} / {value(row, 'before_status', '-')} -> {value(row, 'after_status', '-')}" for row in (value(item, 'changed_items', []) or [])[:8]] or ["- 无"])
    lines.append("移除项：")
    lines.extend([f"- {value(row, 'asset_type', '-')} / {value(row, 'asset_name', '-')}" for row in (value(item, 'removed_items', []) or [])[:8]] or ["- 无"])
    return "\n".join(lines)

def format_impact_detail(item) -> str:
    return "\n".join(
        [
            "配置变更影响预估",
            f"变更类型：{value(item, 'change_type')}",
            f"目标：{value(item, 'target') or '-'}",
            f"风险级别：{value(item, 'risk_level')}",
            f"摘要：{value(item, 'summary')}",
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_approval_detail(item) -> str:
    return "\n".join(
        [
            "配置变更审批预演闭环",
            f"审批编号：{value(item, 'approval_id')}",
            f"变更类型：{value(item, 'change_type')}",
            f"目标：{value(item, 'target') or '-'}",
            f"风险级别：{value(item, 'risk_level')}",
            f"状态：{value(item, 'status')}",
            f"预演摘要：{value(item, 'preview_summary') or '-'}",
            f"执行复盘：{value(item, 'execution_summary') or '-'}",
            "审批留痕：",
            *[f"- {text}" for text in (value(item, "decision_log", []) or [])],
        ]
    )

def format_fix_run_detail(item) -> str:
    return "\n".join(
        [
            "现场问题快速修复中心",
            f"问题数量：{value(item, 'issue_count', 0)}",
            f"高风险：{value(item, 'high_count', 0)}",
            f"已自动修复：{value(item, 'fixed_count', 0)}",
            "建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

def format_action_record_detail(item) -> str:
    return "\n".join(
        [
            "现场问题一键修复动作留痕",
            f"动作：{value(item, 'action_key')}",
            f"标题：{value(item, 'title')}",
            f"状态：{value(item, 'status')}",
            f"摘要：{value(item, 'summary')}",
            f"报告：{value(item, 'report_path') or '-'}",
        ]
    )

def format_review_detail(item) -> str:
    return "\n".join(
        [
            "模型上线效果自动复盘二期",
            f"模型：{value(item, 'model_path') or '-'}",
            f"结论：{value(item, 'verdict')}",
            f"建议：{value(item, 'keep_recommendation')}",
            f"FPS变化：{float(value(item, 'fps_delta', 0.0)):+.2f}",
            f"告警变化：{int(value(item, 'alert_delta', 0)):+d}",
            f"风险分：{float(value(item, 'risk_score', 0.0)):.1f}",
            "中文建议：",
            *[f"- {text}" for text in (value(item, "suggestions", []) or [])],
        ]
    )

