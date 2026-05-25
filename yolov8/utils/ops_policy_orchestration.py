"""Ops policy rule orchestration, schedules, simulations, rollbacks, and trends."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyExecutionRecord,
    OpsPolicyRollbackRecord,
    OpsPolicyRule,
    OpsPolicyScheduleRecord,
    OpsPolicySimulationRecord,
    OpsPolicyTrendSnapshot,
)
from yolov8.utils.ops_policy_storage import (
    _clear_ops_policy_sync_pause_marker,
    _list_policy_records,
    _policy_path,
    _read_policy_rows,
    _recent_ops_policy_cooldown_hit,
    _record_ops_policy_rollback,
    _run_ops_policy_orchestration_entry,
    _write_policy_rows,
)
from yolov8.utils.ops_policy_runtime import (
    _collect_ops_policy_signals,
    _execute_ops_policy_actions,
    _list_policy_registry_sites,
    _match_ops_policy_rule,
    _ops_policy_signal_source_matches,
)


def _list_ops_policy_rules_impl(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[OpsPolicyRule]:
    path = _policy_path(project_root)
    rows = _hub._read_list_payload(path, "rules")
    if not rows:
        defaults = _hub._default_ops_policy_rules()
        _hub._write_list_payload(path, "rules", [asdict(item) for item in defaults])
        rules = defaults
    else:
        rules = [item for item in (_hub._coerce_ops_policy_rule(row) for row in rows) if item is not None]
    if enabled_only:
        rules = [item for item in rules if item.enabled]
    return sorted(rules, key=lambda item: item.updated_at or item.created_at, reverse=True)


def _save_ops_policy_rules_impl(
    rules: list[OpsPolicyRule | dict[str, Any]],
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyRule]:
    normalized: list[OpsPolicyRule] = []
    seen: set[str] = set()
    for item in rules:
        rule = _hub._coerce_ops_policy_rule(item)
        if rule is None or not rule.rule_id or rule.rule_id in seen:
            continue
        seen.add(rule.rule_id)
        normalized.append(rule)
    if not normalized:
        normalized = _hub._default_ops_policy_rules()
    _write_policy_rows(project_root, "rules", [asdict(item) for item in normalized])
    return normalized


def _upsert_ops_policy_rule_impl(
    rule: OpsPolicyRule | dict[str, Any],
    *,
    project_root: str | Path | None = None,
) -> OpsPolicyRule:
    normalized = _hub._coerce_ops_policy_rule(rule)
    if normalized is None:
        raise ValueError("策略规则内容无效。")
    normalized.updated_at = _hub._now_text()
    if not normalized.created_at:
        normalized.created_at = normalized.updated_at
    rules = [item for item in _list_ops_policy_rules_impl(project_root=project_root) if item.rule_id != normalized.rule_id]
    rules.insert(0, normalized)
    _save_ops_policy_rules_impl(rules, project_root=project_root)
    return normalized


def _list_ops_policy_orchestration_runs_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyExecutionRecord]:
    records = _list_policy_records(project_root, "executions", OpsPolicyExecutionRecord)
    records = sorted(records, key=lambda item: item.executed_at, reverse=True)
    return records[:limit] if limit else records


def _run_ops_policy_orchestration_impl(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    site_ids: list[str] | tuple[str, ...] | None = None,
    dry_run: bool = False,
) -> list[OpsPolicyExecutionRecord]:
    root = _hub._get_project_root(project_root)
    selected_rule_ids = {str(item) for item in (rule_ids or []) if str(item).strip()}
    selected_site_ids = {str(item) for item in (site_ids or [])}
    rules = [
        rule
        for rule in _list_ops_policy_rules_impl(project_root=root, enabled_only=True)
        if not selected_rule_ids or rule.rule_id in selected_rule_ids
    ]
    if not rules:
        return []

    signals_by_site = _collect_ops_policy_signals(root)
    report_dir = _hub._ops_center_dir(root) / "policy_orchestration"
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_policy_rows(root, "executions")
    produced: list[OpsPolicyExecutionRecord] = []

    for rule in rules:
        for site_key, signals in signals_by_site.items():
            matched = _match_ops_policy_rule(rule, signals)
            if not matched:
                continue
            site_id = "" if site_key == "__global__" else site_key
            if selected_site_ids and site_id not in selected_site_ids:
                continue
            if not dry_run and _recent_ops_policy_cooldown_hit(rule, site_id=site_id, project_root=root):
                continue
            first_site = next((item for item in matched if item.get("site_name") or item.get("site_id")), {})
            site_name = str(first_site.get("site_name", "") or site_id or "全局")
            group_name = str(first_site.get("group_name", "") or "")
            execution_id = f"ops_policy_exec_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(rule.rule_id + site_id)[:6]}"
            actions = _execute_ops_policy_actions(
                root=root,
                rule=rule,
                site_id=site_id,
                site_name=site_name,
                matched=matched,
                dry_run=dry_run,
            )
            severity = "高" if any(
                str(item.get("severity", "")) in {"高", "严重"} or int(item.get("priority", 5) or 5) <= 2
                for item in matched
            ) else "提醒"
            summary = f"{rule.name} 命中 {len(matched)} 条信号，动作 {len(actions)} 项。"
            suggestions = [
                "建议在运维消息收件箱查看催办状态。",
                "建议在多站点注册表确认暂停同步标记是否需要解除。",
                "建议在周报/月报中心生成本周期报告留档。",
            ]
            markdown_path = report_dir / f"{execution_id}.md"
            lines = [
                "# 运维自动策略编排记录",
                "",
                f"- 执行时间：{_hub._now_text()}",
                f"- 策略：{rule.name}",
                f"- 站点：{site_name}",
                f"- 状态：{'预演' if dry_run else '已执行'}",
                f"- 严重程度：{severity}",
                f"- 命中信号：{len(matched)} 条",
                "",
                "## 命中信号",
            ]
            for item in matched[:20]:
                lines.append(f"- {item.get('source_type', '-')} / {item.get('title', '-')} / {item.get('summary', '-')}")
            lines.extend(["", "## 执行动作"])
            for item in actions:
                lines.append(f"- {item.get('name', '-')}：{item.get('status', '-')}，{item.get('detail', '')}")
            lines.extend(["", "## 中文处置建议", *[f"- {item}" for item in suggestions]])
            markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            record = OpsPolicyExecutionRecord(
                execution_id=execution_id,
                executed_at=_hub._now_text(),
                rule_id=rule.rule_id,
                rule_name=rule.name,
                status="预演" if dry_run else "已执行",
                severity=severity,
                site_id=site_id,
                site_name=site_name,
                group_name=group_name,
                matched_signal_count=len(matched),
                matched_sources=matched[:50],
                actions=actions,
                summary=summary,
                suggestions=suggestions,
                markdown_path=str(markdown_path),
                dry_run=dry_run,
            )
            rows.insert(0, asdict(record))
            produced.append(record)

    if produced:
        _write_policy_rows(root, "executions", rows, limit=300)
    return produced


def _save_ops_policy_schedule_impl(
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "ops_policy_schedule_default",
    enabled: bool = True,
    interval_minutes: int = 30,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    dry_run: bool = False,
    max_retries: int | None = None,
    backoff_minutes: int | None = None,
    note: str = "",
    now: datetime | None = None,
) -> OpsPolicyScheduleRecord:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    now_text = _hub._now_text(current)
    normalized_id = _hub._slug(schedule_id or "ops_policy_schedule_default", "ops_policy_schedule_default")
    rows = _read_policy_rows(root, "schedules")
    existing = next(
        (row for row in rows if isinstance(row, dict) and str(row.get("schedule_id", "")) == normalized_id),
        {},
    )
    interval = max(int(interval_minutes or 30), 1)
    payload = {
        "schedule_id": normalized_id,
        "created_at": str(existing.get("created_at") or now_text),
        "updated_at": now_text,
        "enabled": bool(enabled),
        "interval_minutes": interval,
        "rule_ids": [str(item) for item in (rule_ids or []) if str(item).strip()],
        "dry_run": bool(dry_run),
        "last_run_at": str(existing.get("last_run_at") or ""),
        "next_run_at": _hub._now_text(current + _hub.timedelta(minutes=interval)),
        "last_status": str(existing.get("last_status") or "待执行"),
        "last_execution_ids": list(existing.get("last_execution_ids") or []),
        "produced_count": int(existing.get("produced_count") or 0),
        "failure_count": int(existing.get("failure_count") or 0),
        "retry_count": int(existing.get("retry_count") or 0),
        "max_retries": max(int(max_retries if max_retries is not None else existing.get("max_retries", 2) or 2), 0),
        "backoff_minutes": max(int(backoff_minutes if backoff_minutes is not None else existing.get("backoff_minutes", 5) or 5), 1),
        "next_retry_at": str(existing.get("next_retry_at") or ""),
        "last_error": str(existing.get("last_error") or ""),
        "note": note,
    }
    remaining = [row for row in rows if not (isinstance(row, dict) and str(row.get("schedule_id", "")) == normalized_id)]
    remaining.insert(0, payload)
    _write_policy_rows(root, "schedules", remaining, limit=40)
    return OpsPolicyScheduleRecord(**payload)


def _list_ops_policy_schedules_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsPolicyScheduleRecord]:
    records = _list_policy_records(project_root, "schedules", OpsPolicyScheduleRecord)
    return sorted(records, key=lambda item: item.updated_at or item.created_at, reverse=True)


def _run_due_ops_policy_schedules_impl(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[OpsPolicyScheduleRecord]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    rows = _read_policy_rows(root, "schedules")
    triggered: list[OpsPolicyScheduleRecord] = []
    dirty = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not bool(row.get("enabled", True)):
            continue
        next_run = _hub._parse_time(str(row.get("next_run_at", "") or ""))
        if next_run is not None and next_run > current:
            continue
        rule_ids = [str(item) for item in list(row.get("rule_ids") or []) if str(item).strip()]
        interval = max(int(row.get("interval_minutes", 30) or 30), 1)
        try:
            produced = _run_ops_policy_orchestration_entry(
                project_root=root,
                rule_ids=rule_ids,
                dry_run=bool(row.get("dry_run", False)),
            )
        except Exception as exc:
            retry_count = int(row.get("retry_count", 0) or 0) + 1
            max_retries = max(int(row.get("max_retries", 2) or 0), 0)
            backoff = max(int(row.get("backoff_minutes", 5) or 5), 1)
            delay = min(backoff * (2 ** max(retry_count - 1, 0)), max(interval, backoff))
            can_retry = retry_count <= max_retries
            next_time = current + _hub.timedelta(minutes=delay if can_retry else interval)
            row["updated_at"] = _hub._now_text(current)
            row["last_run_at"] = _hub._now_text(current)
            row["next_run_at"] = _hub._now_text(next_time)
            row["last_execution_ids"] = []
            row["produced_count"] = 0
            row["failure_count"] = int(row.get("failure_count", 0) or 0) + 1
            row["retry_count"] = retry_count if can_retry else 0
            row["next_retry_at"] = _hub._now_text(next_time) if can_retry else ""
            row["last_error"] = str(exc)[:300]
            row["last_status"] = (
                f"失败，{delay} 分钟后第 {retry_count} 次重试"
                if can_retry
                else f"失败，已达到 {max_retries} 次重试上限"
            )
            rows[index] = row
            triggered.append(OpsPolicyScheduleRecord(**row))
            dirty = True
            continue
        row["updated_at"] = _hub._now_text(current)
        row["last_run_at"] = _hub._now_text(current)
        row["next_run_at"] = _hub._now_text(current + _hub.timedelta(minutes=interval))
        row["last_execution_ids"] = [item.execution_id for item in produced]
        row["produced_count"] = len(produced)
        row["last_status"] = f"命中 {len(produced)} 条" if produced else "本次未命中"
        row["retry_count"] = 0
        row["next_retry_at"] = ""
        row["last_error"] = ""
        rows[index] = row
        triggered.append(OpsPolicyScheduleRecord(**row))
        dirty = True
    if dirty:
        _write_policy_rows(root, "schedules", rows, limit=40)
    return triggered
def _simulate_ops_policy_orchestration_impl(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    persist: bool = True,
) -> list[OpsPolicySimulationRecord]:
    root = _hub._get_project_root(project_root)
    selected_rule_ids = {str(item) for item in (rule_ids or []) if str(item).strip()}
    rules = [
        rule
        for rule in _list_ops_policy_rules_impl(project_root=root, enabled_only=True)
        if not selected_rule_ids or rule.rule_id in selected_rule_ids
    ]
    signals_by_site = _collect_ops_policy_signals(root)
    produced: list[OpsPolicySimulationRecord] = []
    generated_at = _hub._now_text()
    for rule in rules:
        for site_key, signals in signals_by_site.items():
            matched = _match_ops_policy_rule(rule, signals)
            if not matched and signals:
                filtered = [
                    item
                    for item in signals
                    if _ops_policy_signal_source_matches(rule, str(item.get("source_type", "")))
                ]
                matched_preview = filtered[:5]
            else:
                matched_preview = matched
            if not matched_preview:
                continue
            site_id = "" if site_key == "__global__" else site_key
            first_site = next((item for item in matched_preview if item.get("site_name") or item.get("site_id")), {})
            site_name = str(first_site.get("site_name", "") or site_id or "全局")
            cooldown_blocked = bool(matched) and _recent_ops_policy_cooldown_hit(rule, site_id=site_id, project_root=root)
            severity = "高" if any(
                str(item.get("severity", "")) in {"高", "严重"} or int(item.get("priority", 5) or 5) <= 2
                for item in matched_preview
            ) else "提醒"
            would_trigger = bool(matched) and not cooldown_blocked
            summary = (
                f"{rule.name} 模拟命中 {len(matched)} 条信号，预计执行 {len(rule.actions or [])} 个动作。"
                if would_trigger
                else f"{rule.name} 当前未达到自动执行条件。"
            )
            if cooldown_blocked:
                summary = f"{rule.name} 已命中，但仍处于冷却期。"
            suggestions = [
                "可先使用预演确认动作影响，再正式执行。",
                "若命中站点仍在暂停同步状态，建议先完成处置复盘后再恢复同步。",
            ]
            produced.append(
                OpsPolicySimulationRecord(
                    simulation_id=f"ops_policy_sim_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(rule.rule_id + site_id)[:6]}",
                    generated_at=generated_at,
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    site_id=site_id,
                    site_name=site_name,
                    severity=severity,
                    would_trigger=would_trigger,
                    cooldown_blocked=cooldown_blocked,
                    matched_signal_count=len(matched),
                    matched_sources=matched_preview[:50],
                    action_preview=list(rule.actions or []),
                    summary=summary,
                    suggestions=suggestions,
                )
            )
    if not produced:
        produced.append(
            OpsPolicySimulationRecord(
                simulation_id=f"ops_policy_sim_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_empty",
                generated_at=generated_at,
                rule_id="",
                rule_name="全部策略",
                site_name="全局",
                would_trigger=False,
                matched_signal_count=0,
                summary="当前没有策略达到命中条件。",
                suggestions=["可在收件箱、健康预测、批量任务或上线观察中积累更多信号后再模拟。"],
            )
        )
    if persist:
        rows = _read_policy_rows(root, "simulations")
        rows = [asdict(item) for item in produced] + rows
        _write_policy_rows(root, "simulations", rows, limit=200)
    return produced


def _list_ops_policy_simulations_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicySimulationRecord]:
    records = _list_policy_records(project_root, "simulations", OpsPolicySimulationRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _release_ops_policy_sync_pause_impl(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    note: str = "",
) -> OpsPolicyRollbackRecord:
    root = _hub._get_project_root(project_root)
    changed = _clear_ops_policy_sync_pause_marker(project_root=root, site_id=site_id)
    action_results = [
        {"name": "解除暂停同步", "status": "已执行", "site_id": item.site_id, "detail": f"{item.site_name} 已恢复可同步"}
        for item in changed
    ]
    status = "已执行" if changed else "跳过"
    summary = f"已解除 {len(changed)} 个站点的策略编排暂停同步标记。" if changed else "未发现需要解除的策略编排暂停同步标记。"
    record = OpsPolicyRollbackRecord(
        rollback_id=f"ops_policy_rollback_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        rolled_back_at=_hub._now_text(),
        rollback_type="解除暂停同步",
        site_id=site_id,
        site_name=changed[0].site_name if len(changed) == 1 else ("全部站点" if not site_id else site_id),
        status=status,
        affected_site_ids=[item.site_id for item in changed],
        action_results=action_results,
        summary=summary,
        note=note,
    )
    return _record_ops_policy_rollback(record, project_root=root)


def _rollback_ops_policy_execution_impl(
    execution_id: str,
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> OpsPolicyRollbackRecord:
    root = _hub._get_project_root(project_root)
    execution = next(
        (item for item in _list_ops_policy_orchestration_runs_impl(project_root=root) if item.execution_id == execution_id),
        None,
    )
    if execution is None:
        raise ValueError(f"未找到策略编排执行记录: {execution_id}")
    action_results: list[dict[str, Any]] = []
    affected = []
    for action in list(execution.actions or []):
        action_name = str(action.get("name", "") or "")
        action_status = str(action.get("status", "") or "")
        if action_name == "暂停站点同步" and action_status in {"已执行", "已记录"}:
            changed = _clear_ops_policy_sync_pause_marker(project_root=root, site_id=execution.site_id)
            affected.extend(changed)
            action_results.append(
                {
                    "name": action_name,
                    "status": "已回滚" if changed else "跳过",
                    "detail": f"已解除 {len(changed)} 个站点同步暂停标记。" if changed else "未找到暂停标记。",
                }
            )
        elif action_name:
            action_results.append(
                {
                    "name": action_name,
                    "status": "需人工确认",
                    "detail": "该动作已经产生外部留痕或工单，不自动删除，仅记录回滚复盘。",
                }
            )
    if not action_results:
        action_results.append({"name": "策略执行", "status": "跳过", "detail": "该执行记录没有可回滚动作。"})
    status = "已执行" if any(item["status"] == "已回滚" for item in action_results) else "已记录"
    record = OpsPolicyRollbackRecord(
        rollback_id=f"ops_policy_rollback_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        rolled_back_at=_hub._now_text(),
        rollback_type="执行回滚",
        execution_id=execution.execution_id,
        site_id=execution.site_id,
        site_name=execution.site_name,
        status=status,
        affected_site_ids=[item.site_id for item in affected],
        action_results=action_results,
        summary=f"策略执行 {execution.rule_name} 已完成回滚复盘，自动处理 {len(affected)} 个站点同步标记。",
        note=note,
    )
    return _record_ops_policy_rollback(record, project_root=root)


def _list_ops_policy_rollbacks_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsPolicyRollbackRecord]:
    records = _list_policy_records(project_root, "rollbacks", OpsPolicyRollbackRecord)
    records = sorted(records, key=lambda item: item.rolled_back_at, reverse=True)
    return records[:limit] if limit else records


def _build_ops_policy_trend_snapshot_impl(
    *,
    project_root: str | Path | None = None,
    days: int = 7,
    now: datetime | None = None,
) -> OpsPolicyTrendSnapshot:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    normalized_days = max(int(days or 7), 1)
    cutoff = current - _hub.timedelta(days=normalized_days - 1)
    start_at = cutoff.replace(hour=0, minute=0, second=0, microsecond=0)
    runs = [
        item for item in _list_ops_policy_orchestration_runs_impl(project_root=root, limit=1000)
        if (_hub._parse_time(item.executed_at) or datetime.min) >= start_at
    ]
    rollbacks = [
        item for item in _list_ops_policy_rollbacks_impl(project_root=root, limit=1000)
        if (_hub._parse_time(item.rolled_back_at) or datetime.min) >= start_at
    ]
    schedules = _list_ops_policy_schedules_impl(project_root=root)
    paused_sites = [
        item
        for item in _list_policy_registry_sites(project_root=root, enabled_only=False)
        if _hub._OPS_POLICY_SYNC_PAUSE_MARKER in str(item.note or "")
    ]
    daily_rows: list[dict[str, Any]] = []
    for offset in range(normalized_days):
        day = (cutoff + _hub.timedelta(days=offset)).date()
        day_runs = [item for item in runs if (_hub._parse_time(item.executed_at) or datetime.min).date() == day]
        day_rollbacks = [item for item in rollbacks if (_hub._parse_time(item.rolled_back_at) or datetime.min).date() == day]
        daily_rows.append(
            {
                "date": day.strftime("%Y-%m-%d"),
                "total": len(day_runs),
                "executed": sum(1 for item in day_runs if not item.dry_run),
                "dry_run": sum(1 for item in day_runs if item.dry_run),
                "high": sum(1 for item in day_runs if item.severity == "高"),
                "rollbacks": len(day_rollbacks),
            }
        )
    rule_map: dict[str, dict[str, Any]] = {}
    site_map: dict[str, dict[str, Any]] = {}
    for item in runs:
        rule_key = item.rule_id or item.rule_name or "未知策略"
        rule_row = rule_map.setdefault(
            rule_key,
            {"rule_id": item.rule_id, "rule_name": item.rule_name or "未知策略", "total": 0, "high": 0, "dry_run": 0},
        )
        rule_row["total"] += 1
        rule_row["high"] += 1 if item.severity == "高" else 0
        rule_row["dry_run"] += 1 if item.dry_run else 0
        site_key = item.site_id or item.site_name or "全局"
        site_row = site_map.setdefault(
            site_key,
            {"site_id": item.site_id, "site_name": item.site_name or "全局", "total": 0, "high": 0},
        )
        site_row["total"] += 1
        site_row["high"] += 1 if item.severity == "高" else 0
    next_run_at = min([item.next_run_at for item in schedules if item.enabled and item.next_run_at] or [""])
    suggestions: list[str] = []
    if paused_sites:
        suggestions.append(f"仍有 {len(paused_sites)} 个站点处于策略编排暂停同步状态，建议完成复盘后恢复。")
    if any(row["high"] > 0 for row in daily_rows[-3:]):
        suggestions.append("近 3 天仍有高风险策略命中，建议查看收件箱和工单闭环。")
    if not schedules:
        suggestions.append("尚未配置策略编排自动运行排程，可启用定时巡检。")
    if not suggestions:
        suggestions.append("策略编排运行平稳，建议保持周报/月报留痕。")
    return OpsPolicyTrendSnapshot(
        generated_at=_hub._now_text(current),
        days=normalized_days,
        total_runs=len(runs),
        executed_count=sum(1 for item in runs if not item.dry_run),
        dry_run_count=sum(1 for item in runs if item.dry_run),
        high_risk_count=sum(1 for item in runs if item.severity == "高"),
        rollback_count=len(rollbacks),
        active_paused_site_count=len(paused_sites),
        schedule_count=len([item for item in schedules if item.enabled]),
        next_run_at=next_run_at,
        daily_rows=daily_rows,
        rule_rows=sorted(rule_map.values(), key=lambda row: (row["total"], row["high"]), reverse=True),
        site_rows=sorted(site_map.values(), key=lambda row: (row["total"], row["high"]), reverse=True),
        suggestions=suggestions,
    )

