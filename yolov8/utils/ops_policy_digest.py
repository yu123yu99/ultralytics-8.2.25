"""Ops policy digest delivery templates, reports, and effect analysis."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyDigestDeliveryTemplate,
    OpsPolicyDigestReport,
    OpsPolicyDigestTemplateEffectRow,
)
from yolov8.utils.ops_policy_metrics import (
    _ops_policy_action_metrics,
    _ops_policy_estimated_risk_reduction,
)
from yolov8.utils.ops_policy_orchestration import (
    _list_ops_policy_orchestration_runs_impl,
    _list_ops_policy_rollbacks_impl,
    _list_ops_policy_schedules_impl,
)
from yolov8.utils.ops_policy_reporting import (
    _build_ops_policy_digest_inbox_payloads,
    _find_ops_policy_digest_delivery_template,
)
from yolov8.utils.ops_policy_runtime import _list_policy_inbox_messages
from yolov8.utils.ops_policy_storage import (
    _list_policy_records,
    _read_policy_rows,
    _write_policy_rows,
)


def _list_ops_policy_digest_delivery_templates_impl(
    *,
    project_root: str | Path | None = None,
    include_builtin: bool = True,
    enabled_only: bool = True,
) -> list[OpsPolicyDigestDeliveryTemplate]:
    root = _hub._get_project_root(project_root)
    records = _list_policy_records(root, "digest_delivery_templates", OpsPolicyDigestDeliveryTemplate)
    if enabled_only:
        records = [item for item in records if bool(item.enabled)]
    if include_builtin:
        builtin_records = _hub._build_builtin_ops_policy_digest_delivery_templates(root)
        existing_ids = {item.template_id for item in records}
        records = [*records, *[item for item in builtin_records if item.template_id not in existing_ids]]
    if enabled_only:
        records = [item for item in records if bool(item.enabled)]
    return sorted(records, key=lambda item: (item.enabled, item.builtin, item.updated_at, item.name), reverse=True)


def _query_ops_policy_digest_delivery_templates_impl(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    site_group: str = "",
    message_type: str = "",
    include_builtin: bool = True,
    enabled_only: bool = False,
) -> list[OpsPolicyDigestDeliveryTemplate]:
    key = str(keyword or "").strip().lower()
    group = str(site_group or "").strip()
    wanted_type = str(message_type or "").strip()
    records = _list_ops_policy_digest_delivery_templates_impl(
        project_root=project_root,
        include_builtin=include_builtin,
        enabled_only=enabled_only,
    )
    if key:
        records = [
            item
            for item in records
            if key in " ".join(
                [
                    item.template_id,
                    item.name,
                    item.site_group,
                    " ".join(item.delivery_site_ids or []),
                    " ".join(item.delivery_site_names or []),
                    " ".join(item.delivery_message_types or []),
                    item.note,
                ]
            ).lower()
        ]
    if group:
        records = [
            item
            for item in records
            if item.site_group == group or group in set(item.delivery_site_ids or []) or group in set(item.delivery_site_names or [])
        ]
    if wanted_type and wanted_type not in {"全部", "all"}:
        records = [item for item in records if wanted_type in set(item.delivery_message_types or [])]
    return records


def _copy_ops_policy_digest_delivery_template_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    new_name: str = "",
    note: str = "",
) -> OpsPolicyDigestDeliveryTemplate:
    root = _hub._get_project_root(project_root)
    source = _find_ops_policy_digest_delivery_template(template_id, project_root=root, include_builtin=True)
    if source is None:
        raise KeyError(f"未找到策略投递模板：{template_id}")
    suffix = _hub._now_text().replace("-", "").replace(":", "").replace(" ", "_")
    display_name = str(new_name or "").strip() or f"{source.name} 副本"
    return _save_ops_policy_digest_delivery_template_impl(
        project_root=root,
        template_id=f"{source.template_id}_copy_{suffix}",
        name=display_name,
        delivery_scope=source.delivery_scope,
        site_group=source.site_group,
        delivery_site_ids=source.delivery_site_ids,
        delivery_message_types=source.delivery_message_types,
        enabled=True,
        note=str(note or f"从模板“{source.name}”复制。"),
    )


def _set_ops_policy_digest_delivery_template_enabled_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
    enabled: bool = True,
) -> OpsPolicyDigestDeliveryTemplate:
    root = _hub._get_project_root(project_root)
    source = _find_ops_policy_digest_delivery_template(template_id, project_root=root, include_builtin=True)
    if source is None:
        raise KeyError(f"未找到策略投递模板：{template_id}")
    if source.builtin:
        raise ValueError("系统预设模板不能禁用，请复制后再调整。")
    return _save_ops_policy_digest_delivery_template_impl(
        project_root=root,
        template_id=source.template_id,
        name=source.name,
        delivery_scope=source.delivery_scope,
        site_group=source.site_group,
        delivery_site_ids=source.delivery_site_ids,
        delivery_message_types=source.delivery_message_types,
        enabled=bool(enabled),
        note=source.note,
    )


def _delete_ops_policy_digest_delivery_template_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    root = _hub._get_project_root(project_root)
    source = _find_ops_policy_digest_delivery_template(template_id, project_root=root, include_builtin=True)
    if source is None:
        raise KeyError(f"未找到策略投递模板：{template_id}")
    if source.builtin:
        raise ValueError("系统预设模板不能删除，请复制后再调整。")
    rows = _read_policy_rows(root, "digest_delivery_templates")
    remaining = [
        row
        for row in rows
        if not (isinstance(row, dict) and str(row.get("template_id", "") or "") == source.template_id)
    ]
    if len(remaining) == len(rows):
        return False
    _write_policy_rows(root, "digest_delivery_templates", remaining)
    return True


def _save_ops_policy_digest_delivery_template_impl(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    name: str = "",
    delivery_scope: str = "all",
    site_group: str = "",
    delivery_site_ids: list[str] | tuple[str, ...] | None = None,
    delivery_message_types: list[str] | tuple[str, ...] | None = None,
    enabled: bool = True,
    note: str = "",
) -> OpsPolicyDigestDeliveryTemplate:
    root = _hub._get_project_root(project_root)
    rows = _read_policy_rows(root, "digest_delivery_templates")
    current = _hub._now_text()
    normalized_scope = _hub._normalize_ops_policy_digest_delivery_scope(delivery_scope)
    normalized_group = str(site_group or "").strip() if normalized_scope == "site_group" else ""
    normalized_template_id = _hub._slug(template_id or name or "ops_policy_digest_delivery_template", "digest_template")
    resolved_site_ids, resolved_site_names = _hub._resolve_ops_policy_digest_delivery_sites(
        root,
        delivery_site_ids if normalized_scope == "selected" else [],
        delivery_site_group=normalized_group,
    )
    display_name = str(name or "").strip()
    if not display_name:
        if normalized_scope == "site_group" and normalized_group:
            display_name = f"{normalized_group}投递模板"
        elif normalized_scope == "selected":
            display_name = "指定站点投递模板"
        else:
            display_name = "全部站点投递模板"
    payload = {
        "template_id": normalized_template_id,
        "name": display_name,
        "created_at": next(
            (
                str(row.get("created_at") or current)
                for row in rows
                if isinstance(row, dict) and str(row.get("template_id", "")) == normalized_template_id
            ),
            current,
        ),
        "updated_at": current,
        "delivery_scope": normalized_scope,
        "site_group": normalized_group,
        "delivery_site_ids": resolved_site_ids,
        "delivery_site_names": resolved_site_names,
        "delivery_message_types": _hub._normalize_ops_policy_digest_message_types(delivery_message_types),
        "enabled": bool(enabled),
        "builtin": False,
        "note": str(note or ""),
    }
    remaining = [
        row
        for row in rows
        if not (isinstance(row, dict) and str(row.get("template_id", "")) == normalized_template_id)
    ]
    remaining.insert(0, payload)
    _write_policy_rows(root, "digest_delivery_templates", remaining, limit=80)
    return OpsPolicyDigestDeliveryTemplate(**payload)


def _resolve_ops_policy_digest_delivery_template_impl(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> OpsPolicyDigestDeliveryTemplate | None:
    root = _hub._get_project_root(project_root)
    wanted = str(template_id or "").strip()
    if not wanted:
        return None
    for item in _list_ops_policy_digest_delivery_templates_impl(project_root=root, include_builtin=True):
        if item.template_id != wanted:
            continue
        if item.delivery_scope == "site_group" and item.site_group:
            site_ids, site_names = _hub._resolve_ops_policy_digest_delivery_sites(root, [], delivery_site_group=item.site_group)
            item.delivery_site_ids = site_ids
            item.delivery_site_names = site_names
        return item
    return None


def _generate_ops_policy_hit_digest_report_impl(
    *,
    project_root: str | Path | None = None,
    period_type: str = "daily",
    anchor_time: datetime | None = None,
    schedule_id: str = "",
    auto_delivered: bool = False,
    delivered_at: str = "",
    delivery_template_id: str | None = None,
    delivery_template_name: str = "",
    delivery_site_group: str | None = None,
    delivery_site_ids: list[str] | tuple[str, ...] | None = None,
    delivery_message_types: list[str] | tuple[str, ...] | None = None,
) -> OpsPolicyDigestReport:
    root = _hub._get_project_root(project_root)
    template = _resolve_ops_policy_digest_delivery_template_impl(delivery_template_id, project_root=root)
    if template is not None:
        delivery_template_name = template.name
        delivery_site_group = template.site_group
        delivery_site_ids = template.delivery_site_ids
        delivery_message_types = template.delivery_message_types
    resolved_site_ids, resolved_site_names = _hub._resolve_ops_policy_digest_delivery_sites(
        root,
        delivery_site_ids,
        delivery_site_group=delivery_site_group,
    )
    resolved_message_types = _hub._normalize_ops_policy_digest_message_types(delivery_message_types)
    normalized_period, start_at, end_at, period_label = _hub._ops_policy_report_window(period_type, anchor_time)
    runs = [
        item for item in _list_ops_policy_orchestration_runs_impl(project_root=root, limit=1000)
        if _hub._time_in_window(item.executed_at, start_at, end_at)
    ]
    rollbacks = [
        item for item in _list_ops_policy_rollbacks_impl(project_root=root, limit=1000)
        if _hub._time_in_window(item.rolled_back_at, start_at, end_at)
    ]
    schedules = _list_ops_policy_schedules_impl(project_root=root)
    retry_failure_count = sum(int(item.failure_count or 0) for item in schedules)
    metrics = _ops_policy_action_metrics(runs)
    risk_reduction = _ops_policy_estimated_risk_reduction(runs, metrics, rollback_count=len(rollbacks))
    report_id = f"ops_policy_digest_{normalized_period}_{end_at.strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration" / "digests"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    json_path = report_dir / f"{report_id}.json"
    title = "策略命中日报" if normalized_period == "daily" else "策略命中周报"
    summary_items = [
        f"策略执行 {len(runs)} 次，其中正式执行 {sum(1 for item in runs if not item.dry_run)} 次、预演 {sum(1 for item in runs if item.dry_run)} 次",
        f"高风险命中 {sum(1 for item in runs if item.severity == '高')} 次，涉及站点 {len({item.site_id or item.site_name for item in runs if item.site_id or item.site_name})} 个",
        f"动作 {metrics['action_total']} 项，失败动作 {metrics['failed_action_count']} 项",
        f"排程累计失败 {retry_failure_count} 次，最近回滚/恢复 {len(rollbacks)} 次",
        f"估算节省人工 {metrics['estimated_manual_minutes_saved']} 分钟，风险压力下降 {risk_reduction:.1f} 分",
    ]
    suggestions: list[str] = []
    if metrics["failed_action_count"] > 0:
        suggestions.append("存在失败动作，建议先查看执行报告并修复外部依赖。")
    if retry_failure_count > 0:
        suggestions.append("自动排程曾触发失败重试，建议检查策略数据源和权限。")
    if not runs:
        suggestions.append("本周期没有策略命中，可继续保持监控或降低规则阈值进行观察。")
    if not suggestions:
        suggestions.append("本周期策略编排运行稳定，建议归档日报/周报用于交付复盘。")
    lines = [
        f"# {title}",
        "",
        f"- 生成时间：{_hub._now_text(end_at)}",
        f"- 周期：{period_label}",
        "",
        "## 核心摘要",
        *[f"- {item}" for item in summary_items],
        "",
        "## 命中明细",
    ]
    if runs:
        for record in runs[:20]:
            lines.append(f"- {record.executed_at} | {record.rule_name} | {record.site_name or '全局'} | {record.summary}")
    else:
        lines.append("- 本周期暂无策略命中。")
    lines.extend(["", "## 动作效果"])
    for row in list(metrics["action_rows"])[:12]:
        lines.append(f"- {row['name']}：成功 {row['success']} 次，失败 {row['failed']} 次，估算节省 {row['manual_minutes_saved']} 分钟")
    if not metrics["action_rows"]:
        lines.append("- 暂无动作效果数据。")
    lines.extend(["", "## 中文建议", *[f"- {item}" for item in suggestions]])
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, title), encoding="utf-8")
    record = OpsPolicyDigestReport(
        report_id=report_id,
        generated_at=_hub._now_text(end_at),
        period_type=normalized_period,
        period_label=period_label,
        start_at=start_at.strftime("%Y-%m-%d %H:%M:%S"),
        end_at=end_at.strftime("%Y-%m-%d %H:%M:%S"),
        total_runs=len(runs),
        executed_count=sum(1 for item in runs if not item.dry_run),
        dry_run_count=sum(1 for item in runs if item.dry_run),
        high_risk_count=sum(1 for item in runs if item.severity == "高"),
        action_total=int(metrics["action_total"]),
        failed_action_count=int(metrics["failed_action_count"]),
        rollback_count=len(rollbacks),
        retry_failure_count=retry_failure_count,
        estimated_manual_minutes_saved=int(metrics["estimated_manual_minutes_saved"]),
        estimated_risk_reduction=risk_reduction,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        json_path=str(json_path),
        schedule_id=str(schedule_id or ""),
        auto_delivered=bool(auto_delivered),
        delivered_at=str(delivered_at or (_hub._now_text(end_at) if auto_delivered else "")),
        delivery_template_id=str(delivery_template_id or ""),
        delivery_template_name=str(delivery_template_name or ""),
        delivery_site_group=str(delivery_site_group or ""),
        delivery_site_ids=resolved_site_ids,
        delivery_site_names=resolved_site_names,
        delivery_message_types=resolved_message_types,
        summary_items=summary_items,
        suggestions=suggestions,
    )
    if record.auto_delivered:
        record.delivered_message_count = len(_build_ops_policy_digest_inbox_payloads(root, record))
    _hub._write_json(json_path, asdict(record))
    rows = _read_policy_rows(root, "digests")
    rows.insert(0, asdict(record))
    _write_policy_rows(root, "digests", rows, limit=120)
    return record


def _list_ops_policy_digest_reports_impl(
    *,
    project_root: str | Path | None = None,
    period_type: str | None = None,
    limit: int | None = None,
) -> list[OpsPolicyDigestReport]:
    records = _list_policy_records(project_root, "digests", OpsPolicyDigestReport)
    if period_type and period_type not in {"全部", "all"}:
        normalized = "daily" if str(period_type).lower() in {"daily", "day", "日报"} else "weekly"
        records = [item for item in records if item.period_type == normalized]
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _build_ops_policy_digest_template_effects_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    limit: int | None = None,
) -> list[OpsPolicyDigestTemplateEffectRow]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    threshold_7d = current - _hub.timedelta(days=7)
    threshold_30d = current - _hub.timedelta(days=30)
    templates = _list_ops_policy_digest_delivery_templates_impl(project_root=root, include_builtin=True, enabled_only=False)
    template_map = {item.template_id: item for item in templates}
    stats: dict[str, dict[str, Any]] = {
        item.template_id: {
            "template": item,
            "delivered_7d": 0,
            "delivered_30d": 0,
            "converted_7d": 0,
            "converted_30d": 0,
            "read_7d": 0,
            "read_30d": 0,
            "pending_30d": 0,
            "last_delivered_at": "",
        }
        for item in templates
    }
    report_template: dict[str, str] = {}
    for report in _list_ops_policy_digest_reports_impl(project_root=root, limit=1000):
        template_id = str(getattr(report, "delivery_template_id", "") or "")
        if not template_id:
            continue
        report_template[str(report.report_id)] = template_id
        stats.setdefault(
            template_id,
            {
                "template": template_map.get(
                    template_id,
                    OpsPolicyDigestDeliveryTemplate(
                        template_id=template_id,
                        name=str(getattr(report, "delivery_template_name", "") or template_id),
                        created_at=str(getattr(report, "generated_at", "") or _hub._now_text()),
                        updated_at=str(getattr(report, "generated_at", "") or _hub._now_text()),
                        delivery_scope="selected" if getattr(report, "delivery_site_ids", []) else "all",
                        site_group=str(getattr(report, "delivery_site_group", "") or ""),
                        delivery_site_ids=list(getattr(report, "delivery_site_ids", []) or []),
                        delivery_site_names=list(getattr(report, "delivery_site_names", []) or []),
                        delivery_message_types=list(getattr(report, "delivery_message_types", []) or []),
                        enabled=True,
                        builtin=False,
                        note="根据历史投递报告自动补齐。",
                    ),
                ),
                "delivered_7d": 0,
                "delivered_30d": 0,
                "converted_7d": 0,
                "converted_30d": 0,
                "read_7d": 0,
                "read_30d": 0,
                "pending_30d": 0,
                "last_delivered_at": "",
            },
        )
        delivered_at = _hub._parse_time(str(getattr(report, "delivered_at", "") or getattr(report, "generated_at", "") or ""))
        if delivered_at is None:
            continue
        if delivered_at >= threshold_30d:
            stats[template_id]["last_delivered_at"] = max(
                str(stats[template_id]["last_delivered_at"] or ""),
                str(getattr(report, "delivered_at", "") or getattr(report, "generated_at", "") or ""),
            )

    for message in _list_policy_inbox_messages(
        project_root=root,
        source_type="策略命中报告",
        auto_sync=True,
        limit=2000,
    ):
        base_report_id = str(message.source_id or "").split(":", 1)[0]
        template_id = report_template.get(base_report_id, "")
        if not template_id:
            for tag in list(getattr(message, "tags", []) or []):
                tag_text = str(tag or "")
                if tag_text.startswith("模板:"):
                    template_id = tag_text.split(":", 1)[1].strip()
                    break
        if not template_id:
            continue
        if template_id not in stats:
            stats[template_id] = {
                "template": template_map.get(
                    template_id,
                    OpsPolicyDigestDeliveryTemplate(
                        template_id=template_id,
                        name=template_id,
                        created_at=_hub._now_text(),
                        updated_at=_hub._now_text(),
                    ),
                ),
                "delivered_7d": 0,
                "delivered_30d": 0,
                "converted_7d": 0,
                "converted_30d": 0,
                "read_7d": 0,
                "read_30d": 0,
                "pending_30d": 0,
                "last_delivered_at": "",
            }
        created_at = _hub._parse_time(str(message.created_at or "")) or datetime.min
        if created_at < threshold_30d:
            continue
        row = stats[template_id]
        row["delivered_30d"] += 1
        if created_at >= threshold_7d:
            row["delivered_7d"] += 1
        status = str(getattr(message, "status", "") or "")
        converted = status == "已转工单" or bool(getattr(message, "converted_ticket_id", ""))
        read = status in {"已读", "已转工单"} or bool(getattr(message, "read_at", ""))
        pending = status == "待办"
        if converted:
            row["converted_30d"] += 1
            if created_at >= threshold_7d:
                row["converted_7d"] += 1
        if read:
            row["read_30d"] += 1
            if created_at >= threshold_7d:
                row["read_7d"] += 1
        if pending:
            row["pending_30d"] += 1
        row["last_delivered_at"] = max(str(row.get("last_delivered_at") or ""), str(message.created_at or ""))

    rows: list[OpsPolicyDigestTemplateEffectRow] = []
    for payload in stats.values():
        template = payload["template"]
        ignored_30d = max(int(payload["read_30d"]) - int(payload["converted_30d"]), 0)
        score = round(
            int(payload["converted_30d"]) * 5
            + int(payload["read_30d"]) * 2
            + int(payload["delivered_30d"])
            - int(payload["pending_30d"]) * 1.5,
            1,
        )
        if int(payload["delivered_30d"]) <= 0:
            suggestion = "近 30 天未投递，可检查是否需要继续保留。"
        elif int(payload["converted_30d"]) > 0:
            suggestion = "已产生工单转化，建议保留并持续观察。"
        elif int(payload["pending_30d"]) > int(payload["read_30d"]):
            suggestion = "待办积压偏多，建议缩小投递范围或提高摘要质量。"
        else:
            suggestion = "投递已被阅读，可继续观察是否带来处置闭环。"
        rows.append(
            OpsPolicyDigestTemplateEffectRow(
                template_id=template.template_id,
                template_name=template.name,
                delivery_scope=template.delivery_scope,
                site_group=template.site_group,
                message_types=list(template.delivery_message_types or []),
                delivered_7d=int(payload["delivered_7d"]),
                delivered_30d=int(payload["delivered_30d"]),
                converted_7d=int(payload["converted_7d"]),
                converted_30d=int(payload["converted_30d"]),
                read_7d=int(payload["read_7d"]),
                read_30d=int(payload["read_30d"]),
                ignored_30d=ignored_30d,
                pending_30d=int(payload["pending_30d"]),
                last_delivered_at=str(payload.get("last_delivered_at") or ""),
                score=score,
                suggestion=suggestion,
            )
        )
    rows = sorted(rows, key=lambda item: (item.score, item.delivered_30d, item.converted_30d, item.template_name), reverse=True)
    return rows[:limit] if limit else rows

