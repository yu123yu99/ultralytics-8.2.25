"""Effect leaderboard calculations for ops policy delivery."""

from __future__ import annotations

from yolov8.utils.ops_policy_delivery_common import (
    Any,
    OpsPolicyEffectLeaderboardRow,
    OpsPolicyExecutionRecord,
    Path,
    _estimate_ops_policy_action_manual_minutes,
    _hub,
    _list_ops_policy_orchestration_runs_impl,
    _list_ops_policy_rollbacks_impl,
    datetime,
)


def _build_ops_policy_effect_leaderboard_impl(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
    group_by: str = "rule",
    limit: int | None = 20,
    now: datetime | None = None,
) -> list[OpsPolicyEffectLeaderboardRow]:
    root = _hub._get_project_root(project_root)
    current = now or datetime.now()
    normalized_days = max(int(days or 30), 1)
    threshold_7d = current - _hub.timedelta(days=7)
    threshold_30d = current - _hub.timedelta(days=30)
    start_at = datetime(current.year, current.month, current.day) - _hub.timedelta(days=normalized_days - 1)
    runs = [
        item for item in _list_ops_policy_orchestration_runs_impl(project_root=root, limit=2000)
        if _hub._time_in_window(item.executed_at, start_at, current)
    ]
    if not runs:
        return []
    rollbacks = [
        item for item in _list_ops_policy_rollbacks_impl(project_root=root, limit=1000)
        if _hub._time_in_window(item.rolled_back_at, start_at, current)
    ]
    execution_map = {str(item.execution_id or ""): item for item in runs if str(item.execution_id or "").strip()}
    normalized_group = "site" if str(group_by).lower() in {"site", "站点"} else "rule"
    total_runs = max(len(runs), 1)
    total_7d_runs = max(sum(1 for item in runs if (_hub._parse_time(str(item.executed_at or "")) or datetime.min) >= threshold_7d), 1)
    total_30d_runs = max(sum(1 for item in runs if (_hub._parse_time(str(item.executed_at or "")) or datetime.min) >= threshold_30d), 1)
    buckets: dict[str, dict[str, Any]] = {}

    def bucket_identity(record: OpsPolicyExecutionRecord) -> tuple[str, str]:
        if normalized_group == "site":
            return (
                str(record.site_id or record.site_name or "__global__"),
                str(record.site_name or record.site_id or "全局"),
            )
        return (
            str(record.rule_id or record.rule_name or "__unknown_rule__"),
            str(record.rule_name or record.rule_id or "未命名策略"),
        )

    for record in runs:
        scope_id, scope_name = bucket_identity(record)
        bucket = buckets.setdefault(
            scope_id,
            {
                "scope_id": scope_id,
                "scope_name": scope_name,
                "total_runs": 0,
                "high_risk_count": 0,
                "action_total": 0,
                "failed_action_count": 0,
                "estimated_manual_minutes_saved": 0,
                "rollback_count": 0,
                "last_run_at": "",
                "recent_7d_runs": 0,
                "recent_30d_runs": 0,
                "action_total_7d": 0,
                "action_total_30d": 0,
                "failed_action_count_7d": 0,
                "failed_action_count_30d": 0,
                "estimated_manual_minutes_saved_7d": 0,
                "estimated_manual_minutes_saved_30d": 0,
                "rollback_count_7d": 0,
                "rollback_count_30d": 0,
            },
        )
        bucket["total_runs"] += 1
        bucket["high_risk_count"] += 1 if str(record.severity or "") in {"高", "严重"} else 0
        actions = list(record.actions or [])
        failed_actions = sum(1 for item in actions if str(item.get("status", "") or "") == "失败")
        manual_minutes = _estimate_ops_policy_action_manual_minutes(actions)
        bucket["action_total"] += len(actions)
        bucket["failed_action_count"] += failed_actions
        bucket["estimated_manual_minutes_saved"] += manual_minutes
        executed_at = _hub._parse_time(str(record.executed_at or "")) or datetime.min
        if executed_at >= threshold_7d:
            bucket["recent_7d_runs"] += 1
            bucket["action_total_7d"] += len(actions)
            bucket["failed_action_count_7d"] += failed_actions
            bucket["estimated_manual_minutes_saved_7d"] += manual_minutes
        if executed_at >= threshold_30d:
            bucket["recent_30d_runs"] += 1
            bucket["action_total_30d"] += len(actions)
            bucket["failed_action_count_30d"] += failed_actions
            bucket["estimated_manual_minutes_saved_30d"] += manual_minutes
        last_run_at = str(record.executed_at or "")
        if last_run_at > str(bucket["last_run_at"]):
            bucket["last_run_at"] = last_run_at

    for rollback in rollbacks:
        execution = execution_map.get(str(rollback.execution_id or ""))
        if execution is None:
            continue
        scope_id, _scope_name = bucket_identity(execution)
        if scope_id not in buckets:
            continue
        bucket = buckets[scope_id]
        bucket["rollback_count"] += 1
        rolled_back_at = _hub._parse_time(str(rollback.rolled_back_at or "")) or datetime.min
        if rolled_back_at >= threshold_7d:
            bucket["rollback_count_7d"] += 1
        if rolled_back_at >= threshold_30d:
            bucket["rollback_count_30d"] += 1

    rows = [
        OpsPolicyEffectLeaderboardRow(
            scope_type=normalized_group,
            scope_id=str(bucket["scope_id"]),
            scope_name=str(bucket["scope_name"]),
            total_runs=int(bucket["total_runs"]),
            hit_rate=round(int(bucket["total_runs"]) * 100 / total_runs, 1),
            failure_rate=round(int(bucket["failed_action_count"]) * 100 / max(int(bucket["action_total"]), 1), 1)
            if int(bucket["action_total"]) > 0 else 0.0,
            estimated_manual_minutes_saved=int(bucket["estimated_manual_minutes_saved"]),
            rollback_count=int(bucket["rollback_count"]),
            high_risk_count=int(bucket["high_risk_count"]),
            last_run_at=str(bucket["last_run_at"]),
            recent_7d_runs=int(bucket["recent_7d_runs"]),
            recent_30d_runs=int(bucket["recent_30d_runs"]),
            hit_rate_7d=round(int(bucket["recent_7d_runs"]) * 100 / total_7d_runs, 1),
            hit_rate_30d=round(int(bucket["recent_30d_runs"]) * 100 / total_30d_runs, 1),
            failure_rate_7d=round(int(bucket["failed_action_count_7d"]) * 100 / max(int(bucket["action_total_7d"]), 1), 1)
            if int(bucket["action_total_7d"]) > 0 else 0.0,
            failure_rate_30d=round(int(bucket["failed_action_count_30d"]) * 100 / max(int(bucket["action_total_30d"]), 1), 1)
            if int(bucket["action_total_30d"]) > 0 else 0.0,
            estimated_manual_minutes_saved_7d=int(bucket["estimated_manual_minutes_saved_7d"]),
            estimated_manual_minutes_saved_30d=int(bucket["estimated_manual_minutes_saved_30d"]),
            rollback_count_7d=int(bucket["rollback_count_7d"]),
            rollback_count_30d=int(bucket["rollback_count_30d"]),
            manual_minutes_delta=(
                int(bucket["estimated_manual_minutes_saved_7d"])
                - max(
                    int(bucket["estimated_manual_minutes_saved_30d"]) - int(bucket["estimated_manual_minutes_saved_7d"]),
                    0,
                )
            ),
            hit_rate_delta=round(
                round(int(bucket["recent_7d_runs"]) * 100 / total_7d_runs, 1)
                - round(int(bucket["recent_30d_runs"]) * 100 / total_30d_runs, 1),
                1,
            ),
            failure_rate_delta=round(
                (
                    round(int(bucket["failed_action_count_7d"]) * 100 / max(int(bucket["action_total_7d"]), 1), 1)
                    if int(bucket["action_total_7d"]) > 0 else 0.0
                ) - (
                    round(int(bucket["failed_action_count_30d"]) * 100 / max(int(bucket["action_total_30d"]), 1), 1)
                    if int(bucket["action_total_30d"]) > 0 else 0.0
                ),
                1,
            ),
        )
        for bucket in buckets.values()
    ]
    rows = sorted(
        rows,
        key=lambda item: (
            item.hit_rate,
            item.estimated_manual_minutes_saved,
            item.total_runs,
            -item.failure_rate,
        ),
        reverse=True,
    )
    return rows[:limit] if limit else rows


__all__ = ["_build_ops_policy_effect_leaderboard_impl"]
