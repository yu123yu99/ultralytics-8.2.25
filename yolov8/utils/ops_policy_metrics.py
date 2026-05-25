"""运维策略统计与排程 helper。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import OpsPolicyExecutionRecord


def _estimate_ops_policy_action_manual_minutes(actions: list[dict[str, Any]] | None) -> int:
    total = 0
    for action in list(actions or []):
        name = str(action.get("name", "") or "")
        status = str(action.get("status", "") or "")
        if status not in {"已执行", "已记录"}:
            continue
        if "巡检" in name:
            total += 20
        elif "工单" in name:
            total += 15
        elif "暂停" in name:
            total += 10
        elif "周报" in name or "日报" in name:
            total += 8
        elif "催办" in name:
            total += 5
    return total


def _ops_policy_action_metrics(runs: list[OpsPolicyExecutionRecord]) -> dict[str, Any]:
    counters = {
        "action_total": 0,
        "failed_action_count": 0,
        "ticket_count": 0,
        "inspection_count": 0,
        "sync_pause_count": 0,
        "reminder_count": 0,
        "weekly_note_count": 0,
    }
    action_rows: dict[str, dict[str, Any]] = {}
    for record in runs:
        for action in list(record.actions or []):
            name = str(action.get("name", "") or "未命名动作")
            status = str(action.get("status", "") or "")
            counters["action_total"] += 1
            counters["failed_action_count"] += 1 if status == "失败" else 0
            counters["ticket_count"] += 1 if "工单" in name and status in {"已执行", "已记录"} else 0
            counters["inspection_count"] += 1 if "巡检" in name and status in {"已执行", "已记录"} else 0
            counters["sync_pause_count"] += 1 if "暂停站点同步" in name and status in {"已执行", "已记录"} else 0
            counters["reminder_count"] += 1 if "催办" in name and status in {"已执行", "已记录"} else 0
            counters["weekly_note_count"] += 1 if "周报" in name and status in {"已执行", "已记录"} else 0
            row = action_rows.setdefault(
                name,
                {"name": name, "total": 0, "success": 0, "failed": 0, "manual_minutes_saved": 0},
            )
            row["total"] += 1
            row["success"] += 1 if status in {"已执行", "已记录"} else 0
            row["failed"] += 1 if status == "失败" else 0
    manual_minutes = (
        counters["inspection_count"] * 20
        + counters["ticket_count"] * 15
        + counters["sync_pause_count"] * 10
        + counters["weekly_note_count"] * 8
        + counters["reminder_count"] * 5
    )
    for row in action_rows.values():
        name = str(row["name"])
        if "巡检" in name:
            row["manual_minutes_saved"] = int(row["success"]) * 20
        elif "工单" in name:
            row["manual_minutes_saved"] = int(row["success"]) * 15
        elif "暂停" in name:
            row["manual_minutes_saved"] = int(row["success"]) * 10
        elif "周报" in name:
            row["manual_minutes_saved"] = int(row["success"]) * 8
        elif "催办" in name:
            row["manual_minutes_saved"] = int(row["success"]) * 5
    counters["estimated_manual_minutes_saved"] = manual_minutes
    counters["action_rows"] = sorted(action_rows.values(), key=lambda item: (item["success"], item["total"]), reverse=True)
    return counters


def _ops_policy_estimated_risk_reduction(
    runs: list[OpsPolicyExecutionRecord],
    metrics: dict[str, Any],
    rollback_count: int = 0,
) -> float:
    high_risk_handled = sum(1 for item in runs if item.severity == "高" and not item.dry_run)
    signal_total = sum(int(item.matched_signal_count or 0) for item in runs if not item.dry_run)
    raw_score = (
        high_risk_handled * 10
        + signal_total * 1.5
        + int(metrics.get("inspection_count", 0)) * 3
        + int(metrics.get("ticket_count", 0)) * 4
        + int(metrics.get("sync_pause_count", 0)) * 5
        + int(metrics.get("reminder_count", 0)) * 2
        - int(metrics.get("failed_action_count", 0)) * 5
        - rollback_count * 3
    )
    return round(max(raw_score, 0.0), 1)


def _next_ops_policy_digest_schedule_run(
    period_type: str,
    hour: int,
    minute: int,
    weekday: int = 0,
    now: datetime | None = None,
) -> datetime:
    current = now or datetime.now()
    target = current.replace(
        hour=max(0, min(int(hour), 23)),
        minute=max(0, min(int(minute), 59)),
        second=0,
        microsecond=0,
    )
    normalized = "daily" if str(period_type).lower() in {"daily", "day", "日报"} else "weekly"
    if normalized == "daily":
        if target <= current:
            target += _hub.timedelta(days=1)
        return target
    target_weekday = max(0, min(int(weekday), 6))
    days_ahead = (target_weekday - target.weekday()) % 7
    candidate = target + _hub.timedelta(days=days_ahead)
    if candidate <= current:
        candidate += _hub.timedelta(days=7)
    return candidate
