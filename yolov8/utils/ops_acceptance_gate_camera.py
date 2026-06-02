"""Camera health scoring and degradation helpers."""

from __future__ import annotations

from yolov8.utils.ops_acceptance_gate_common import *  # noqa: F403

__all__ = [
    'evaluate_camera_health_and_degrade',
    'list_camera_health_snapshots',
    'list_camera_health_camera_options',
]


def _optional_positive_limit(limit: object) -> int | None:
    if limit is None:
        return None
    try:
        value = int(limit)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if value > 0 else None


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return _to_float(value, default)
    except OverflowError:
        return default


def _safe_bool(value: object, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "unknown", "none", "null", "n/a", "na", "-", "未知"}:
        return default
    if text in {"1", "true", "yes", "y", "on", "online", "是", "在线", "启用"}:
        return True
    if text in {"0", "false", "no", "n", "off", "offline", "否", "离线", "禁用"}:
        return False
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return bool(number)


def _non_negative_int(value: object) -> int:
    return max(int(_safe_float(value, 0.0)), 0)


def _camera_stats_by_id(stats_by_camera: object) -> dict[str, dict[str, Any]]:
    if not isinstance(stats_by_camera, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for camera_id, stats in stats_by_camera.items():
        normalized[str(camera_id)] = stats if isinstance(stats, dict) else {}
    return normalized


def evaluate_camera_health_and_degrade(
    *,
    project_root: str | Path | None = None,
    stats_by_camera: dict[str, dict[str, Any]] | None = None,
    apply_degrade: bool = False,
    persist: bool = True,
    stale_after_s: float = 15.0,
) -> list[CameraHealthRecord]:
    """评估摄像头健康评分，必要时自动降级摄像头级策略。"""
    root = _get_project_root(project_root)
    stats_by_camera = _camera_stats_by_id(stats_by_camera)
    stale_after_s = max(_safe_float(stale_after_s, 15.0), 0.0)
    policies = list_camera_inference_policies(project_root=root)
    known_ids = {item.camera_id for item in policies}
    for camera_id in stats_by_camera:
        if str(camera_id) not in known_ids:
            policies.append(CameraInferencePolicy(camera_id=str(camera_id), camera_label=str(camera_id)))
    tickets = list_alert_tickets(project_root=root)
    ticket_counts: dict[str, int] = {}
    for ticket in tickets:
        if ticket.status in ("待处理", "处理中"):
            ticket_counts[ticket.camera_id or "未绑定摄像头"] = ticket_counts.get(ticket.camera_id or "未绑定摄像头", 0) + 1

    checked_at = _now_text()
    now_ts = time.time()
    records: list[CameraHealthRecord] = []
    for policy in policies:
        stats = stats_by_camera.get(policy.camera_id, stats_by_camera.get(str(policy.camera_id), {})) or {}
        fps = max(_safe_float(stats.get("fps", 0.0), 0.0), 0.0)
        online = _safe_bool(stats.get("online", True), True)
        last_seen = max(_safe_float(stats.get("last_seen", 0.0), 0.0), 0.0)
        drop_count = _non_negative_int(stats.get("drop_count", stats.get("drops", 0)))
        error_count = _non_negative_int(stats.get("error_count", stats.get("errors", 0)))
        score = 100.0
        issues: list[str] = []
        suggestions: list[str] = []
        status = "健康"
        if not policy.enabled:
            score -= 15
            issues.append("摄像头策略当前未启用。")
        if not policy.source:
            score -= 8
            suggestions.append("建议补充摄像头源地址，方便现场定位和恢复。")
        if not stats:
            online = False
            score -= 28
            status = "未上报"
            issues.append("尚未收到该摄像头的实时状态上报。")
            suggestions.append("建议启动对应视频源或主控台后，再观察摄像头健康评分。")
        elif last_seen and now_ts - last_seen > stale_after_s:
            online = False
            score -= 45
            status = "信号中断"
            issues.append(f"最近 {now_ts - last_seen:.0f} 秒未收到实时状态上报。")
            suggestions.append("建议检查视频线程、网络链路、摄像头供电与 RTSP 连接。")
        else:
            if not online or fps <= 0:
                score -= 65
                status = "离线"
                issues.append("摄像头离线或没有有效帧率。")
                suggestions.append("检查摄像头供电、网络、RTSP 地址和权限。")
            elif fps < 5:
                score -= 35
                status = "严重低帧率"
                issues.append(f"当前 FPS 仅 {fps:.1f}，低于现场稳定运行要求。")
                suggestions.append("建议降低分辨率、切换轻量模型或检查网络抖动。")
            elif fps < 10:
                score -= 18
                status = "低帧率"
                issues.append(f"当前 FPS 为 {fps:.1f}，建议持续观察。")
                suggestions.append("建议在低峰期复测并检查解码压力。")
            if drop_count:
                score -= min(drop_count * 3, 18)
                issues.append(f"检测到 {drop_count} 次卡顿/丢帧。")
            if error_count:
                score -= min(error_count * 5, 25)
                issues.append(f"检测到 {error_count} 次采集异常。")
        open_ticket_count = ticket_counts.get(policy.camera_id, 0)
        if open_ticket_count:
            score -= min(open_ticket_count * 5, 20)
            issues.append(f"仍有 {open_ticket_count} 条待处理告警工单。")
        score = max(0.0, min(score, 100.0))
        degrade_action = "无需降级"
        if score < 45:
            degrade_action = "已暂停该摄像头策略" if apply_degrade else "建议暂停该摄像头策略并切换人工巡检"
            if apply_degrade and policy.enabled:
                save_camera_inference_policy(
                    policy.camera_id,
                    policy.camera_label,
                    source=policy.source,
                    model_path=policy.model_path,
                    confidence=policy.confidence,
                    roi=policy.roi,
                    alert_rule=policy.alert_rule,
                    enabled=False,
                    project_root=root,
                )
        elif score < 70:
            target_conf = max(policy.confidence, 0.4)
            degrade_action = (
                f"已将置信度阈值提升到 {target_conf:.2f}"
                if apply_degrade
                else f"建议临时将置信度阈值提升到 {target_conf:.2f}"
            )
            if apply_degrade and target_conf > policy.confidence:
                save_camera_inference_policy(
                    policy.camera_id,
                    policy.camera_label,
                    source=policy.source,
                    model_path=policy.model_path,
                    confidence=target_conf,
                    roi=policy.roi,
                    alert_rule=policy.alert_rule,
                    enabled=policy.enabled,
                    project_root=root,
                )
        if score < 70 and not suggestions:
            suggestions.append("建议在生产驾驶舱持续观察，并保留现场截图用于复盘。")
        final_status = status
        if final_status == "健康":
            if score < 45:
                final_status = "高风险"
            elif score < 70:
                final_status = "需降级"
        records.append(
            CameraHealthRecord(
                camera_id=policy.camera_id,
                camera_label=policy.camera_label or policy.camera_id,
                checked_at=checked_at,
                score=round(score, 1),
                status=final_status,
                fps=fps,
                online=online,
                policy_enabled=policy.enabled,
                drop_count=drop_count,
                error_count=error_count,
                degrade_action=degrade_action,
                issues=issues,
                suggestions=suggestions,
            )
        )
    records.sort(key=lambda item: item.score)
    if persist:
        rows = _read_list_payload(_camera_health_index_path(root), "records")
        rows.insert(0, {"checked_at": checked_at, "records": [asdict(item) for item in records]})
        _write_list_payload(_camera_health_index_path(root), "records", rows[:200])
    return records

def list_camera_health_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    rows = _read_list_payload(_camera_health_index_path(project_root), "records")
    for row in rows:
        if not isinstance(row, dict):
            continue
        records: list[CameraHealthRecord] = []
        for item in row.get("records", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                records.append(CameraHealthRecord(**item))
            except TypeError:
                continue
        snapshots.append(
            {
                "checked_at": str(row.get("checked_at") or ""),
                "records": records,
            }
        )
    snapshots.sort(key=lambda item: item.get("checked_at", ""), reverse=True)
    normalized_limit = _optional_positive_limit(limit)
    return snapshots[:normalized_limit] if normalized_limit else snapshots

def list_camera_health_camera_options(
    *,
    project_root: str | Path | None = None,
) -> list[tuple[str, str]]:
    labels: dict[str, str] = {}
    for policy in list_camera_inference_policies(project_root=project_root):
        camera_id = str(policy.camera_id or "").strip()
        if not camera_id:
            continue
        labels[camera_id] = policy.camera_label or camera_id
    for snapshot in list_camera_health_snapshots(project_root=project_root, limit=60):
        for record in snapshot.get("records", []) or []:
            camera_id = str(getattr(record, "camera_id", "") or "").strip()
            if not camera_id:
                continue
            labels.setdefault(camera_id, getattr(record, "camera_label", "") or camera_id)
    return sorted(labels.items(), key=lambda item: item[1])
