"""Inspection drills for ops policy delivery."""

from __future__ import annotations

from yolov8.utils.ops_policy_delivery_common import (
    Any,
    OpsPolicyInspectionDrillReport,
    Path,
    _hub,
    _list_ops_policy_schedules_impl,
    _list_policy_records,
    _read_policy_rows,
    _resolve_ops_policy_digest_delivery_template_impl,
    _simulate_ops_policy_orchestration_impl,
    _write_policy_rows,
    asdict,
    datetime,
)
from yolov8.utils.ops_policy_delivery_conflicts import _detect_ops_policy_conflicts_impl
from yolov8.utils.ops_policy_delivery_digest_schedule import _list_ops_policy_digest_schedules_impl


def _run_ops_policy_inspection_drill_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    persist: bool = True,
) -> OpsPolicyInspectionDrillReport:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    current_text = _hub._now_text(current)
    schedules = _list_ops_policy_schedules_impl(project_root=root)
    digest_schedules = _list_ops_policy_digest_schedules_impl(project_root=root)
    simulations = _simulate_ops_policy_orchestration_impl(project_root=root, persist=False)
    conflicts = _detect_ops_policy_conflicts_impl(project_root=root)
    due_schedules = [
        item
        for item in schedules
        if item.enabled and ((_hub._parse_time(item.next_run_at) or current) <= current)
    ]
    due_digest_schedules = [
        item
        for item in digest_schedules
        if item.enabled and ((_hub._parse_time(item.next_run_at) or current) <= current)
    ]
    rows: list[dict[str, Any]] = []
    for item in due_schedules:
        rows.append(
            {
                "类型": "策略排程",
                "对象": item.schedule_id,
                "预计动作": "预演" if item.dry_run else "正式策略编排",
                "时间": item.next_run_at or current_text,
            }
        )
    expected_message_count = 0
    for item in due_digest_schedules:
        template = _resolve_ops_policy_digest_delivery_template_impl(item.delivery_template_id, project_root=root) if item.delivery_template_id else None
        message_types = list(getattr(template, "delivery_message_types", []) or item.delivery_message_types or ["overview"])
        site_ids = list(getattr(template, "delivery_site_ids", []) or item.delivery_site_ids or [])
        scope_count = max(len(site_ids), 1)
        expected = scope_count * max(len(message_types), 1) if item.auto_deliver else 0
        expected_message_count += expected
        rows.append(
            {
                "类型": "策略报告投递",
                "对象": item.schedule_id,
                "预计动作": f"生成{'日报' if item.period_type == 'daily' else '周报'}并投递 {expected} 条消息",
                "时间": item.next_run_at or current_text,
            }
        )
    for item in simulations[:20]:
        rows.append(
            {
                "类型": "策略命中模拟",
                "对象": str(getattr(item, "rule_name", "") or getattr(item, "rule_id", "")),
                "预计动作": str(getattr(item, "summary", "") or ("会触发" if getattr(item, "would_trigger", False) else "不会触发")),
                "时间": str(getattr(item, "generated_at", "") or current_text),
            }
        )
    for issue in conflicts[:20]:
        rows.append(
            {
                "类型": "规则冲突",
                "对象": issue.target,
                "预计动作": issue.summary,
                "时间": issue.detected_at,
            }
        )
    suggestions: list[str] = []
    if conflicts:
        suggestions.append(f"发现 {len(conflicts)} 个冲突或风险项，建议上线前先处理高/中风险项。")
    if not due_schedules and not due_digest_schedules:
        suggestions.append("今天当前时刻没有到期排程，可继续查看后续日历或手动演练。")
    if any(getattr(item, "would_trigger", False) for item in simulations):
        suggestions.append("演练中存在会触发的策略，建议确认动作审批和工单模板是否就绪。")
    if not suggestions:
        suggestions.append("演练未发现明显阻塞，可以进入上线前人工确认。")
    drill_id = f"ops_policy_drill_{current.strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration" / "inspection_drills"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{drill_id}.md"
    json_path = report_dir / f"{drill_id}.json"
    summary = (
        f"演练覆盖策略排程 {len(schedules)} 个、到期 {len(due_schedules)} 个；"
        f"策略模拟 {len(simulations)} 条、预计触发 {sum(1 for item in simulations if getattr(item, 'would_trigger', False))} 条；"
        f"预计投递消息 {expected_message_count} 条；发现冲突 {len(conflicts)} 个。"
    )
    record = OpsPolicyInspectionDrillReport(
        drill_id=drill_id,
        generated_at=current_text,
        schedule_count=len(schedules),
        due_schedule_count=len(due_schedules),
        simulation_count=len(simulations),
        would_trigger_count=sum(1 for item in simulations if getattr(item, "would_trigger", False)),
        digest_schedule_count=len(digest_schedules),
        expected_digest_count=len(due_digest_schedules),
        expected_message_count=expected_message_count,
        conflict_count=len(conflicts),
        summary=summary,
        suggestions=suggestions,
        rows=rows,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    lines = [
        "# 一键巡检演练报告",
        "",
        f"- 生成时间：{record.generated_at}",
        f"- 摘要：{record.summary}",
        "",
        "## 演练明细",
    ]
    lines.extend([f"- {row['类型']} | {row['对象']} | {row['预计动作']}" for row in rows] or ["- 暂无演练明细。"])
    lines.extend(["", "## 中文建议", *[f"- {item}" for item in suggestions]])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _hub._write_json(json_path, asdict(record))
    if persist:
        payload_rows = _read_policy_rows(root, "inspection_drills")
        payload_rows.insert(0, asdict(record))
        _write_policy_rows(root, "inspection_drills", payload_rows, limit=80)
    return record


def _list_ops_policy_inspection_drills_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyInspectionDrillReport]:
    records = _list_policy_records(project_root, "inspection_drills", OpsPolicyInspectionDrillReport)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = ["_run_ops_policy_inspection_drill_impl", "_list_ops_policy_inspection_drills_impl"]
