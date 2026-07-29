"""Inspection, trend, and safety helpers for ops governance."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsGovernanceInspectionRunRecord,
    OpsGovernanceInspectionScheduleRecord,
    OpsGovernanceSafetyExecutionRecord,
    OpsGovernanceSafetyPreview,
    OpsGovernanceTrendPoint,
    OpsGovernanceTrendSnapshot,
    OpsLedgerIndexRepairRecord,
)
from yolov8.governance.ops_governance_ledger import _sync_ops_center_sqlite_ledger_impl


logger = logging.getLogger(__name__)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _governance_risk_level(
    *,
    issue_count: int,
    slow_query_count: int,
    failed_sync_count: int,
    pending_approval_count: int,
) -> str:
    if failed_sync_count or pending_approval_count >= 3:
        return "高风险"
    if issue_count or slow_query_count or pending_approval_count:
        return "中风险"
    return "提醒"


def _normalize_ops_governance_reason(reason: str, fallback: str) -> str:
    text = str(reason or "").strip()
    if not text:
        return fallback
    mojibake_markers = ("\u93b5\u5b2a\u59e9", "\u5a0c\u8364\u608a", "\u5bb8\u2103", "\u7039\u6c2d\u6902")
    return fallback if any(marker in text for marker in mojibake_markers) else text


def _normalize_ops_governance_inspection_schedule(
    record: OpsGovernanceInspectionScheduleRecord,
) -> OpsGovernanceInspectionScheduleRecord:
    payload = asdict(record)
    if not str(payload.get("last_status", "") or "").strip() or "绛夊緟" in str(payload.get("last_status", "")):
        payload["last_status"] = "等待巡检"
    if "娌荤悊" in str(payload.get("message_type", "")) or not str(payload.get("message_type", "")).strip():
        payload["message_type"] = "治理巡检"
    if "鍏ㄩ儴" in str(payload.get("site_scope", "")) or not str(payload.get("site_scope", "")).strip():
        payload["site_scope"] = "全部站点"
    if "鎻愰啋" in str(payload.get("risk_threshold", "")) or not str(payload.get("risk_threshold", "")).strip():
        payload["risk_threshold"] = "提醒"
    return OpsGovernanceInspectionScheduleRecord(**payload)


def _get_ops_governance_inspection_schedule_impl(
    *,
    project_root: str | Path | None = None,
) -> OpsGovernanceInspectionScheduleRecord:
    payload = _hub._read_json(_hub._ops_governance_path(project_root), {})
    data = payload.get("governance_inspection_schedule", {}) if isinstance(payload, dict) else {}
    if isinstance(data, dict) and data:
        try:
            return _normalize_ops_governance_inspection_schedule(OpsGovernanceInspectionScheduleRecord(**data))
        except TypeError:
            allowed = OpsGovernanceInspectionScheduleRecord.__dataclass_fields__
            filtered = {key: value for key, value in data.items() if key in allowed}
            return _normalize_ops_governance_inspection_schedule(OpsGovernanceInspectionScheduleRecord(**filtered))
    next_run = _hub._now_text(datetime.now() + timedelta(hours=24))
    return OpsGovernanceInspectionScheduleRecord(
        schedule_id="ops_governance_daily_inspection",
        updated_at=_hub._now_text(),
        last_status="等待巡检",
        message_type="治理巡检",
        site_scope="全部站点",
        risk_threshold="提醒",
        next_run_at=next_run,
    )


def _save_ops_governance_inspection_schedule_impl(
    *,
    project_root: str | Path | None = None,
    enabled: bool | None = None,
    interval_hours: int | None = None,
    deliver_to_inbox: bool | None = None,
    site_scope: str | None = None,
    risk_threshold: str | None = None,
    note: str | None = None,
) -> OpsGovernanceInspectionScheduleRecord:
    root = _hub._get_project_root(project_root)
    current = asdict(_normalize_ops_governance_inspection_schedule(_get_ops_governance_inspection_schedule_impl(project_root=root)))
    if enabled is not None:
        current["enabled"] = bool(enabled)
    if interval_hours is not None:
        current["interval_hours"] = max(1, int(interval_hours))
    if deliver_to_inbox is not None:
        current["deliver_to_inbox"] = bool(deliver_to_inbox)
    if site_scope is not None:
        current["site_scope"] = str(site_scope or "全部站点").strip() or "全部站点"
    if risk_threshold is not None:
        current["risk_threshold"] = str(risk_threshold or "提醒").strip() or "提醒"
    if note is not None:
        current["note"] = str(note or "").strip()
    current["updated_at"] = _hub._now_text()
    if not str(current.get("next_run_at", "") or "").strip():
        hours = max(1, int(current.get("interval_hours", 24) or 24))
        current["next_run_at"] = _hub._now_text(datetime.now() + timedelta(hours=hours))
    payload = _hub._read_json(_hub._ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    payload["governance_inspection_schedule"] = current
    payload["updated_at"] = _hub._now_text()
    _hub._write_json(_hub._ops_governance_path(root), payload)
    return OpsGovernanceInspectionScheduleRecord(**current)


def _list_ops_governance_inspection_runs_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceInspectionRunRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "governance_inspection_runs",
        OpsGovernanceInspectionRunRecord,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _run_ops_governance_inspection_once_impl(
    *,
    project_root: str | Path | None = None,
    schedule_id: str = "",
    deliver_to_inbox: bool = True,
    reason: str = "手动巡检",
) -> OpsGovernanceInspectionRunRecord:
    root = _hub._get_project_root(project_root)
    reason_text = _normalize_ops_governance_reason(reason, "手动巡检")
    report = _hub.export_ops_governance_report(project_root=root)
    issues = _hub.detect_ops_quick_fix_issues(project_root=root)
    slow_queries = _hub.list_ops_ledger_slow_queries(project_root=root, limit=20)
    failed_metrics = [
        item
        for item in _hub.list_ops_ledger_sync_metrics(project_root=root, limit=20)
        if item.status == "失败"
    ]
    pending_approvals = _hub.query_ops_config_change_approvals(project_root=root, status="待审批")
    risk_level = _governance_risk_level(
        issue_count=len(issues),
        slow_query_count=len(slow_queries),
        failed_sync_count=len(failed_metrics),
        pending_approval_count=len(pending_approvals),
    )
    run_id = f"ops_governance_inspection_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    summary = (
        f"{reason_text}完成：待办问题 {len(issues)} 个，慢查询 {len(slow_queries)} 条，"
        f"同步失败 {len(failed_metrics)} 次，待审批 {len(pending_approvals)} 条。"
    )
    suggestions = list(report.suggestions or [])
    if risk_level == "高风险":
        suggestions.insert(0, "建议立即查看治理报告，并将高风险项转为处置工单。")
    elif risk_level == "中风险":
        suggestions.insert(0, "建议当天完成治理项复核，避免问题累积到现场运行。")
    else:
        suggestions.insert(0, "当前治理巡检正常，建议继续保持自动巡检和日报投递。")
    record = OpsGovernanceInspectionRunRecord(
        run_id=run_id,
        generated_at=_hub._now_text(),
        schedule_id=schedule_id,
        status="已完成",
        risk_level=risk_level,
        report_id=report.report_id,
        markdown_path=report.markdown_path,
        html_path=report.html_path,
        pdf_path=report.pdf_path,
        summary=summary,
        issue_count=len(issues),
        slow_query_count=len(slow_queries),
        failed_sync_count=len(failed_metrics),
        pending_approval_count=len(pending_approvals),
        suggestions=suggestions[:10],
    )
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "governance_inspection_runs")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "governance_inspection_runs", rows[:180])
    if deliver_to_inbox:
        try:
            messages = _hub.sync_ops_message_inbox(project_root=root)
            matched = next((item for item in messages if item.source_id == record.run_id), None)
            if matched is not None:
                record.inbox_message_id = matched.message_id
                rows[0] = asdict(record)
                _hub._write_list_payload(_hub._ops_governance_path(root), "governance_inspection_runs", rows[:180])
        except Exception as exc:
            logger.warning("Failed to synchronize governance inspection inbox record: %s", exc)
    return record


def _run_due_ops_governance_inspection_impl(
    *,
    project_root: str | Path | None = None,
    reason: str = "治理中心定时巡检",
) -> OpsGovernanceInspectionRunRecord | None:
    root = _hub._get_project_root(project_root)
    reason_text = _normalize_ops_governance_reason(reason, "治理中心定时巡检")
    schedule = _get_ops_governance_inspection_schedule_impl(project_root=root)
    if not schedule.enabled:
        return None
    next_dt = _hub._parse_time(schedule.next_run_at)
    if next_dt is not None and datetime.now() < next_dt:
        return None
    record = _run_ops_governance_inspection_once_impl(
        project_root=root,
        schedule_id=schedule.schedule_id,
        deliver_to_inbox=schedule.deliver_to_inbox,
        reason=reason_text,
    )
    current = asdict(schedule)
    current.update(
        {
            "last_run_at": record.generated_at,
            "last_status": f"{reason_text}已完成，风险：{record.risk_level}",
            "last_report_id": record.report_id,
            "next_run_at": _hub._now_text(
                datetime.now() + timedelta(hours=max(1, int(schedule.interval_hours or 24)))
            ),
            "updated_at": _hub._now_text(),
        }
    )
    payload = _hub._read_json(_hub._ops_governance_path(root), {})
    if not isinstance(payload, dict):
        payload = {}
    payload["governance_inspection_schedule"] = current
    payload["updated_at"] = _hub._now_text()
    _hub._write_json(_hub._ops_governance_path(root), payload)
    return record


def _build_ops_governance_trend_snapshot_impl(
    *,
    project_root: str | Path | None = None,
    days: int = 7,
) -> OpsGovernanceTrendSnapshot:
    root = _hub._get_project_root(project_root)
    day_count = max(1, min(int(days or 7), 90))
    today = datetime.now().date()
    labels = [(today - timedelta(days=offset)).strftime("%Y-%m-%d") for offset in range(day_count - 1, -1, -1)]
    buckets = {
        label: {
            "date": label,
            "durations": [],
            "slow_query_count": 0,
            "failed_sync_count": 0,
            "pending_approval_count": 0,
            "compression_bytes": 0,
        }
        for label in labels
    }
    for item in _hub.list_ops_ledger_sync_metrics(project_root=root, limit=500):
        label = str(item.finished_at or "")[:10]
        if label not in buckets:
            continue
        if item.status == "失败":
            buckets[label]["failed_sync_count"] += 1
        else:
            buckets[label]["durations"].append(float(item.duration_ms or 0.0))
    for item in _hub.list_ops_ledger_slow_queries(project_root=root, limit=500):
        label = str(item.created_at or "")[:10]
        if label in buckets:
            buckets[label]["slow_query_count"] += 1
    for item in _hub.list_ops_config_change_approvals(project_root=root, limit=500):
        label = str(item.updated_at or item.created_at or "")[:10]
        if label in buckets and item.status in {"待审批", "已批准"}:
            buckets[label]["pending_approval_count"] += 1
    for item in _hub.list_ops_center_compression_records(project_root=root, limit=500):
        label = str(item.created_at or "")[:10]
        if label in buckets:
            buckets[label]["compression_bytes"] += int(item.archived_bytes or 0)
    points: list[dict[str, Any]] = []
    for label in labels:
        bucket = buckets[label]
        point = OpsGovernanceTrendPoint(
            date=label,
            avg_sync_duration_ms=round(_hub._average_values(list(bucket["durations"])), 2),
            slow_query_count=int(bucket["slow_query_count"]),
            failed_sync_count=int(bucket["failed_sync_count"]),
            pending_approval_count=int(bucket["pending_approval_count"]),
            compression_bytes=int(bucket["compression_bytes"]),
        )
        points.append(asdict(point))
    trend_id = f"ops_governance_trend_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "trends"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{trend_id}.md"
    json_path = report_dir / f"{trend_id}.json"
    total_slow = sum(int(item["slow_query_count"]) for item in points)
    total_failed = sum(int(item["failed_sync_count"]) for item in points)
    total_pending = sum(int(item["pending_approval_count"]) for item in points)
    summary = f"近 {day_count} 天：慢查询 {total_slow} 条，同步失败 {total_failed} 次，待审批波动 {total_pending} 条次。"
    lines = [
        "# 运维治理趋势图表",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 统计周期：近 {day_count} 天",
        f"- 摘要：{summary}",
        "",
        "## 趋势明细",
        "| 日期 | 同步耗时ms | 慢查询 | 同步失败 | 待审批 | 压缩体积 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in points:
        lines.append(
            f"| {item['date']} | {item['avg_sync_duration_ms']:.1f} | {item['slow_query_count']} | "
            f"{item['failed_sync_count']} | {item['pending_approval_count']} | {_hub._format_bytes(item['compression_bytes'])} |"
        )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    snapshot = OpsGovernanceTrendSnapshot(
        trend_id=trend_id,
        generated_at=_hub._now_text(),
        days=day_count,
        points=points,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(snapshot))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "governance_trend_snapshots")
    rows.insert(0, asdict(snapshot))
    _hub._write_list_payload(_hub._ops_governance_path(root), "governance_trend_snapshots", rows[:120])
    return snapshot


def _list_ops_governance_trend_snapshots_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceTrendSnapshot]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "governance_trend_snapshots",
        OpsGovernanceTrendSnapshot,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _ops_governance_risk_from_score(score: float) -> str:
    if score >= 80:
        return "严重"
    if score >= 60:
        return "高"
    if score >= 35:
        return "中"
    if score >= 15:
        return "提醒"
    return "低"


def _preview_ops_governance_safety_action_impl(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    target: str = "",
    payload: dict[str, Any] | None = None,
) -> OpsGovernanceSafetyPreview:
    root = _hub._get_project_root(project_root)
    action = str(action_key or "").strip() or "governance_inspection"
    payload = dict(payload or {})
    action_titles = {
        "sync_ledger": "增量同步 SQLite 台账",
        "repair_sqlite": "SQLite 索引自修复",
        "governance_inspection": "生成治理巡检日报",
        "monthly_compression": "长期数据压缩",
        "quick_fix_auto": "执行安全自动修复",
        "cold_restore": "冷数据恢复到临时区",
    }
    base_score = {
        "sync_ledger": 20,
        "repair_sqlite": 42,
        "governance_inspection": 18,
        "monthly_compression": 55,
        "quick_fix_auto": 68,
        "cold_restore": 48,
    }.get(action, 35)
    issues = _hub.detect_ops_quick_fix_issues(project_root=root)
    failed_sync = [
        item
        for item in _hub.list_ops_ledger_sync_metrics(project_root=root, limit=20)
        if item.status == "失败"
    ]
    slow_queries = _hub.list_ops_ledger_slow_queries(project_root=root, limit=20)
    pending_approvals = _hub.query_ops_config_change_approvals(project_root=root, status="待审批")
    risk_score = float(base_score)
    if any(item.severity == "高" for item in issues):
        risk_score += 8
    if failed_sync:
        risk_score += 8
    if len(slow_queries) >= 3:
        risk_score += 5
    if len(pending_approvals) >= 3:
        risk_score += 5
    risk_score = min(risk_score, 100.0)
    risk_level = _ops_governance_risk_from_score(risk_score)
    impacted_items = [
        {"类型": "现场问题", "对象": "快速修复清单", "影响": f"当前待处理 {len(issues)} 项"},
        {
            "类型": "SQLite",
            "对象": str(_hub._ops_ledger_db_path(root)),
            "影响": f"同步失败 {len(failed_sync)} 次，慢查询 {len(slow_queries)} 条",
        },
        {"类型": "配置审批", "对象": "审批台账", "影响": f"待审批 {len(pending_approvals)} 条"},
    ]
    if target:
        impacted_items.append({"类型": "目标参数", "对象": target, "影响": "将作为本次动作的目标过滤条件"})
    warnings: list[str] = []
    if action in {"monthly_compression", "quick_fix_auto", "repair_sqlite"}:
        warnings.append("该动作会写入治理台账或维护 SQLite，执行前建议确认当前没有其他长任务正在运行。")
    if action == "quick_fix_auto":
        warnings.append("自动修复只会执行安全动作；会改变现场状态的动作仍需要人工确认。")
    if action == "cold_restore":
        warnings.append("冷数据恢复只写入临时查看区，不覆盖在线热层数据。")
    if risk_level in {"高", "严重"}:
        warnings.append("当前风险较高，请先查看影响范围，再勾选确认执行。")
    suggestions = [
        "先执行预演并查看影响项，再决定是否确认执行。",
        "执行后请保留自动生成的留痕报告，便于现场复盘。",
    ]
    preview_id = f"ops_safety_preview_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "safety_valve"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{preview_id}.md"
    json_path = report_dir / f"{preview_id}.json"
    lines = [
        "# 治理自动执行安全阀预演",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 动作：{action_titles.get(action, action)}",
        f"- 目标：{target or '-'}",
        f"- 风险评分：{risk_score:.1f}",
        f"- 风险级别：{risk_level}",
        f"- 需要确认：{'是' if risk_score >= 35 or action in {'monthly_compression', 'quick_fix_auto', 'repair_sqlite'} else '否'}",
        "",
        "## 影响范围",
        *[f"- {item['类型']} / {item['对象']}：{item['影响']}" for item in impacted_items],
        "",
        "## 风险提示",
        *([f"- {item}" for item in warnings] or ["- 暂无额外风险提示。"]),
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    preview = OpsGovernanceSafetyPreview(
        preview_id=preview_id,
        generated_at=_hub._now_text(),
        action_key=action,
        title=action_titles.get(action, action),
        target=str(target or "").strip(),
        risk_score=round(risk_score, 1),
        risk_level=risk_level,
        requires_confirmation=bool(risk_score >= 35 or action in {"monthly_compression", "quick_fix_auto", "repair_sqlite"}),
        impacted_items=impacted_items,
        warnings=warnings,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(preview) | {"payload": payload})
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "governance_safety_previews")
    rows.insert(0, asdict(preview))
    _hub._write_list_payload(_hub._ops_governance_path(root), "governance_safety_previews", rows[:120])
    return preview


def _list_ops_governance_safety_previews_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSafetyPreview]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "governance_safety_previews",
        OpsGovernanceSafetyPreview,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _execute_ops_governance_safety_action_impl(
    action_key: str = "",
    *,
    project_root: str | Path | None = None,
    preview_id: str = "",
    confirmed: bool = False,
    target: str = "",
    note: str = "",
) -> OpsGovernanceSafetyExecutionRecord:
    root = _hub._get_project_root(project_root)
    preview = next(
        (item for item in _list_ops_governance_safety_previews_impl(project_root=root) if item.preview_id == preview_id),
        None,
    )
    if preview is None:
        preview = _preview_ops_governance_safety_action_impl(action_key, project_root=root, target=target)
    status = "已完成"
    summary = ""
    report_path = preview.markdown_path
    payload: dict[str, Any] = {"note": note}
    if preview.requires_confirmation and not confirmed:
        status = "等待人工确认"
        summary = f"{preview.title} 风险级别为 {preview.risk_level}，需要勾选确认后再执行。"
    else:
        action = preview.action_key
        if action == "sync_ledger":
            snapshot = _hub.run_ops_ledger_incremental_sync(project_root=root, reason="治理安全阀")
            summary = f"已完成 SQLite 台账同步，记录 {snapshot.record_count} 条。"
            report_path = snapshot.markdown_path
            payload["snapshot_id"] = snapshot.snapshot_id
        elif action == "repair_sqlite":
            repair = _hub.repair_ops_ledger_index_health(project_root=root, note=note or "治理安全阀执行。")
            summary = repair.summary
            report_path = repair.markdown_path
            payload["repair_id"] = repair.repair_id
        elif action == "governance_inspection":
            run = _run_ops_governance_inspection_once_impl(project_root=root, deliver_to_inbox=True, reason="治理安全阀")
            summary = run.summary
            report_path = run.markdown_path
            payload["run_id"] = run.run_id
        elif action == "monthly_compression":
            record = _hub.run_ops_center_monthly_compression(project_root=root, retention_days=30)
            summary = record.summary
            report_path = record.markdown_path
            payload["compression_id"] = record.compression_id
        elif action == "quick_fix_auto":
            record = _hub.run_ops_quick_fix_center(project_root=root, auto_fix=True)
            summary = f"快速修复扫描完成，问题 {record.issue_count} 个，自动修复 {record.fixed_count} 个。"
            report_path = record.markdown_path
            payload["run_id"] = record.run_id
        elif action == "cold_restore":
            record = _hub.execute_ops_center_cold_restore(project_root=root, keyword=preview.target or target, limit=20)
            summary = record.summary
            report_path = record.markdown_path
            payload["restore_id"] = record.restore_id
        else:
            status = "未执行"
            summary = f"暂不支持的安全阀动作：{action}。"
    execution_id = f"ops_safety_exec_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "safety_valve"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{execution_id}.md"
    json_path = report_dir / f"{execution_id}.json"
    lines = [
        "# 治理自动执行安全阀留痕",
        "",
        f"- 执行时间：{_hub._now_text()}",
        f"- 动作：{preview.title}",
        f"- 状态：{status}",
        f"- 已确认：{'是' if confirmed else '否'}",
        f"- 风险：{preview.risk_level} / {preview.risk_score:.1f}",
        f"- 摘要：{summary}",
        f"- 关联报告：{report_path or '-'}",
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsGovernanceSafetyExecutionRecord(
        execution_id=execution_id,
        executed_at=_hub._now_text(),
        preview_id=preview.preview_id,
        action_key=preview.action_key,
        title=preview.title,
        status=status,
        confirmed=bool(confirmed),
        risk_score=preview.risk_score,
        risk_level=preview.risk_level,
        summary=summary,
        report_path=str(report_path or ""),
        payload=payload,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "governance_safety_executions")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "governance_safety_executions", rows[:160])
    return record


def _list_ops_governance_safety_executions_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsGovernanceSafetyExecutionRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "governance_safety_executions",
        OpsGovernanceSafetyExecutionRecord,
    )
    records = sorted(records, key=lambda item: item.executed_at, reverse=True)
    return records[:limit] if limit else records


def _repair_ops_ledger_index_health_impl(
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> OpsLedgerIndexRepairRecord:
    root = _hub._get_project_root(project_root)
    db_path = _hub._ops_ledger_db_path(root)
    before = db_path.stat().st_size if db_path.exists() else 0
    snapshot = _sync_ops_center_sqlite_ledger_impl(project_root=root, rebuild=True)
    if db_path.exists():
        with sqlite3.connect(db_path) as conn:
            conn.execute("VACUUM")
    after = db_path.stat().st_size if db_path.exists() else 0
    repair_id = f"ops_ledger_repair_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "ledger_health"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{repair_id}.md"
    json_path = report_dir / f"{repair_id}.json"
    suggestions = [
        "已完成全量索引重建和 SQLite 压缩，建议重新执行一次高频搜索确认耗时。",
        "如果慢查询仍然偏多，建议优先按模块、时间范围和风险级别缩小查询范围。",
    ]
    summary = f"SQLite 索引维护完成：{_hub._format_bytes(before)} -> {_hub._format_bytes(after)}，记录 {snapshot.record_count} 条。"
    lines = [
        "# SQLite 索引自修复记录",
        "",
        f"- 执行时间：{_hub._now_text()}",
        f"- 修复摘要：{summary}",
        f"- 快照编号：{snapshot.snapshot_id}",
        f"- 备注：{note or '-'}",
        "",
        "## 后续建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsLedgerIndexRepairRecord(
        repair_id=repair_id,
        created_at=_hub._now_text(),
        db_size_before=int(before or 0),
        db_size_after=int(after or 0),
        snapshot_id=snapshot.snapshot_id,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        suggestions=suggestions,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "ledger_index_repairs")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "ledger_index_repairs", rows[:120])
    return record
