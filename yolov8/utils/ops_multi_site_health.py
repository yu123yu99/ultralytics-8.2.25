"""Multi-site health prediction, trend, and topology helpers."""

from __future__ import annotations

from yolov8.apps.notification_delivery import (
    NotificationDeliveryPolicy,
    apply_notification_delivery_state,
    dispatch_notification,
    recover_stale_notification_delivery,
)
from yolov8.utils.ops_feature_hub_compat import (
    Any,
    MultiSiteHealthPredictionFollowupRecord,
    MultiSiteHealthSnapshotRecord,
    MultiSiteHealthTrendBundle,
    MultiSiteHealthTrendPoint,
    MultiSiteTopologyEdge,
    MultiSiteTopologyNode,
    MultiSiteTopologySnapshot,
    Path,
    _average_values,
    _get_project_root,
    _list_records_from_index,
    _multi_site_health_prediction_followup_path,
    _multi_site_health_prediction_path,
    _multi_site_health_snapshot_path,
    _multi_site_topology_path,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _resolve_site_group_name,
    _sha1_text,
    _to_float,
    _write_json,
    _write_list_payload,
    asdict,
    build_multi_site_ops_overview,
    datetime,
    list_alert_tickets,
    list_multi_site_registry_sites,
    run_field_inspection_template,
    timedelta,
)
from yolov8.utils.ops_notification_store import JsonListRecordStore

__all__ = [
    "list_multi_site_health_snapshots",
    "record_multi_site_health_snapshot",
    "generate_multi_site_health_predictions",
    "list_multi_site_health_prediction_followups",
    "run_multi_site_health_prediction_followups",
    "generate_multi_site_health_trend_report",
    "build_multi_site_topology_snapshot",
    "list_multi_site_topology_snapshots",
]

_COMPAT_NAMES = (
    "Any",
    "MultiSiteHealthPredictionFollowupRecord",
    "MultiSiteHealthSnapshotRecord",
    "MultiSiteHealthTrendBundle",
    "MultiSiteHealthTrendPoint",
    "MultiSiteTopologyEdge",
    "MultiSiteTopologyNode",
    "MultiSiteTopologySnapshot",
    "Path",
    "_average_values",
    "_get_project_root",
    "_list_records_from_index",
    "_multi_site_health_prediction_followup_path",
    "_multi_site_health_prediction_path",
    "_multi_site_health_snapshot_path",
    "_multi_site_topology_path",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_resolve_site_group_name",
    "_sha1_text",
    "_to_float",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "build_multi_site_ops_overview",
    "datetime",
    "list_alert_tickets",
    "list_multi_site_registry_sites",
    "run_field_inspection_template",
    "timedelta",
)

def list_multi_site_health_snapshots(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    limit: int | None = None,
) -> list[MultiSiteHealthSnapshotRecord]:
    """读取多站点健康快照记录。"""

    records = _list_records_from_index(
        _multi_site_health_snapshot_path(project_root),
        "snapshots",
        MultiSiteHealthSnapshotRecord,
    )
    if site_id:
        records = [item for item in records if item.site_id == site_id]
    records = sorted(records, key=lambda item: item.recorded_at, reverse=True)
    return records[:limit] if limit else records

def record_multi_site_health_snapshot(
    *,
    project_root: str | Path | None = None,
    site_roots: Any = None,
    recorded_at: datetime | None = None,
) -> list[MultiSiteHealthSnapshotRecord]:
    """记录当前多站点健康状态快照，供趋势页展示。"""

    root = _get_project_root(project_root)
    captured_at = recorded_at or datetime.now()
    site_map = {item.site_id: item for item in list_multi_site_registry_sites(project_root=root)}
    overview_records = build_multi_site_ops_overview(site_roots=site_roots, project_root=root, persist=False)
    rows = _read_list_payload(_multi_site_health_snapshot_path(root), "snapshots")
    produced: list[MultiSiteHealthSnapshotRecord] = []
    for item in overview_records:
        site_root = Path(item.project_root).resolve()
        tickets = list_alert_tickets(project_root=site_root)
        site_cfg = site_map.get(item.site_id)
        record = MultiSiteHealthSnapshotRecord(
            snapshot_id=f"site_health_{item.site_id}_{captured_at.strftime('%Y%m%d_%H%M%S_%f')}",
            recorded_at=_now_text(captured_at),
            site_id=item.site_id,
            site_name=item.site_name,
            group_name=_resolve_site_group_name(site_cfg) if site_cfg else "未分组",
            project_root=item.project_root,
            risk_score=item.risk_score,
            risk_level=item.risk_level,
            open_ticket_total=item.open_ticket_total,
            alert_total=len(tickets),
            latest_stability_status=item.latest_stability_status,
        )
        produced.append(record)
        rows.insert(0, asdict(record))
    _write_list_payload(_multi_site_health_snapshot_path(root), "snapshots", rows[:5000])
    return produced

def generate_multi_site_health_predictions(
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    period_days: int = 30,
) -> list[dict[str, Any]]:
    """基于近 7/30 天健康快照生成多站点风险预测预警。"""

    root = _get_project_root(project_root)
    days = 30 if int(period_days or 30) >= 30 else 7
    start_dt = datetime.now() - timedelta(days=days - 1)
    group_text = str(site_group or "").strip()
    snapshots = []
    for item in list_multi_site_health_snapshots(project_root=root):
        parsed = _parse_time(item.recorded_at)
        if parsed is None or parsed < start_dt:
            continue
        if group_text and group_text not in {"全部站点", "全部分组"} and item.group_name != group_text:
            continue
        snapshots.append(item)

    by_site: dict[str, list[MultiSiteHealthSnapshotRecord]] = {}
    for item in snapshots:
        by_site.setdefault(item.site_id, []).append(item)

    predictions: list[dict[str, Any]] = []
    for items in by_site.values():
        ordered = sorted(items, key=lambda value: value.recorded_at)
        if not ordered:
            continue
        first = ordered[0]
        latest = ordered[-1]
        risk_delta = _to_float(latest.risk_score) - _to_float(first.risk_score)
        alert_delta = int(latest.alert_total or 0) - int(first.alert_total or 0)
        ticket_delta = int(latest.open_ticket_total or 0) - int(first.open_ticket_total or 0)
        predicted_risk = max(0.0, min(100.0, _to_float(latest.risk_score) + risk_delta))
        warnings: list[str] = []
        suggestions: list[str] = []
        stability_text = str(latest.latest_stability_status or "")
        if predicted_risk >= 75 or risk_delta >= 15:
            warnings.append("未来风险可能上升")
            suggestions.append("建议提前安排巡检，核对站点模型版本、摄像头状态和未闭环工单。")
        if alert_delta >= 3 or int(latest.alert_total or 0) >= 5:
            warnings.append("告警数量可能上升")
            suggestions.append("建议回放近期告警规则，排查误报、漏报和规则冲突。")
        if ticket_delta > 0 or any(keyword in stability_text for keyword in ("离线", "断流", "低 FPS", "卡顿", "异常")):
            warnings.append("可能出现掉线或 FPS 下降")
            suggestions.append("建议检查摄像头网络、RTSP 流稳定性和现场供电。")
        risk_level = "高" if predicted_risk >= 75 else "中" if predicted_risk >= 45 or warnings else "低"
        predictions.append(
            {
                "site_id": latest.site_id,
                "site_name": latest.site_name,
                "group_name": latest.group_name,
                "period_days": days,
                "latest_risk_score": round(_to_float(latest.risk_score), 2),
                "predicted_risk_score": round(predicted_risk, 2),
                "risk_delta": round(risk_delta, 2),
                "alert_delta": alert_delta,
                "ticket_delta": ticket_delta,
                "risk_level": risk_level,
                "warnings": warnings or ["暂未发现明显上升风险"],
                "suggestions": suggestions or ["保持日常采样与健康趋势复盘。"],
                "latest_stability_status": stability_text,
            }
        )

    predictions = sorted(
        predictions,
        key=lambda item: (-_to_float(item.get("predicted_risk_score", 0.0)), -len(item.get("warnings", [])), str(item.get("site_name", ""))),
    )
    report_id = f"multi_site_health_prediction_{days}d_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _ops_center_dir(root) / "multi_site_health_predictions"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 多站点健康预测预警",
        "",
        f"- 生成时间：{_now_text()}",
        f"- 统计周期：近 {days} 天",
        f"- 分组筛选：{group_text or '全部站点'}",
        f"- 预测站点数：{len(predictions)}",
        "",
        "## 预测明细",
    ]
    if predictions:
        for item in predictions:
            lines.append(
                f"- {item['site_name']}：预测风险 {item['predicted_risk_score']:.1f}（{item['risk_level']}），"
                f"风险变化 {item['risk_delta']:+.1f}，告警变化 {item['alert_delta']:+d}，"
                f"预警：{'；'.join(item['warnings'])}"
            )
    else:
        lines.append("- 暂无可用于预测的多站点健康快照。")
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    payload = {
        "report_id": report_id,
        "generated_at": _now_text(),
        "period_days": days,
        "site_group": group_text,
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
        "predictions": predictions,
    }
    _write_json(json_path, payload)
    rows = _read_list_payload(_multi_site_health_prediction_path(root), "reports")
    rows.insert(0, payload)
    _write_list_payload(_multi_site_health_prediction_path(root), "reports", rows[:100])
    for item in predictions:
        item["prediction_report_path"] = str(markdown_path)
    return predictions

def _send_health_prediction_followup_notification(
    record: MultiSiteHealthPredictionFollowupRecord,
    sender=None,
    *,
    notification_hub=None,
    on_state_change=None,
    force: bool = False,
) -> bool:
    message = (
        f"健康预测自动联动：{record.site_name}\n"
        f"风险等级：{record.risk_level} / {record.predicted_risk_score:.1f}\n"
        f"预警：{'；'.join(record.warnings) or '暂无'}\n"
        f"建议：{'；'.join(record.suggestions) or '请进入健康趋势页查看详情。'}"
    )
    notification_hub_factory = None
    if notification_hub is None and not callable(sender):
        from yolov8.core.notification_hub import NotificationHub

        notification_hub_factory = NotificationHub.instance

    def _state_changed(state):
        applied = apply_notification_delivery_state(record, state)
        if applied and callable(on_state_change):
            on_state_change(record, state)

    state = dispatch_notification(
        message=message,
        sender=sender,
        notification_hub=notification_hub,
        notification_hub_factory=notification_hub_factory,
        send_kwargs={
            "rule_id": record.event_id,
            "force": force,
            "rule_name": "健康预测自动联动",
            "triggered_at": record.created_at,
            "matched_classes": f"{record.site_name} / {record.risk_level}",
            "clip_path": record.report_path
            or record.prediction_report_path
            or "多站点健康趋势页",
        },
        on_state_change=_state_changed,
    )
    return state.dispatch_accepted

def list_multi_site_health_prediction_followups(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteHealthPredictionFollowupRecord]:
    """读取健康预测自动联动记录。"""

    records = _list_records_from_index(
        _multi_site_health_prediction_followup_path(project_root),
        "events",
        MultiSiteHealthPredictionFollowupRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def run_multi_site_health_prediction_followups(
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    period_days: int = 30,
    notification_sender=None,
    notification_hub=None,
    config=None,
    create_inspection_task: bool = True,
) -> list[MultiSiteHealthPredictionFollowupRecord]:
    """把高风险健康预测自动推送到消息中心，并生成预防性巡检任务。"""

    root = _get_project_root(project_root)
    now_dt = datetime.now()
    policy = NotificationDeliveryPolicy.from_config(config)
    predictions = generate_multi_site_health_predictions(
        project_root=root,
        site_group=site_group,
        period_days=period_days,
    )
    existing = list_multi_site_health_prediction_followups(project_root=root, limit=500)
    recovered = [
        item
        for item in existing
        if recover_stale_notification_delivery(
            item,
            policy=policy,
            now=now_dt,
        )
    ]
    if not predictions and not recovered:
        return []
    existing_keys = {
        (item.site_id, "|".join(sorted(item.warnings)), str(item.created_at)[:10])
        for item in existing
    }
    site_map = {
        item.site_id: item
        for item in list_multi_site_registry_sites(
            project_root=root,
            enabled_only=False,
        )
    }
    followup_store = JsonListRecordStore(
        path=_multi_site_health_prediction_followup_path(root),
        collection="events",
        id_field="event_id",
        limit=500,
        sort_field="created_at",
    )
    report_dir = _ops_center_dir(root) / "multi_site_health_prediction_followups"
    report_dir.mkdir(parents=True, exist_ok=True)
    created_at = _now_text(now_dt)
    today_key = created_at[:10]
    produced: list[MultiSiteHealthPredictionFollowupRecord] = []

    for item in predictions:
        warnings = [str(text) for text in item.get("warnings", []) if "暂未发现明显上升风险" not in str(text)]
        if not warnings:
            continue
        site_id = str(item.get("site_id", "") or "")
        event_key = (site_id, "|".join(sorted(warnings)), today_key)
        if event_key in existing_keys:
            continue

        site_cfg = site_map.get(site_id)
        target_root = Path(site_cfg.project_root).resolve() if site_cfg and str(site_cfg.project_root or "").strip() else root
        template_key = "camera_enable" if any("掉线" in text or "FPS" in text for text in warnings) else "delivery"
        inspection = None
        if create_inspection_task:
            try:
                inspection = run_field_inspection_template(template_key, project_root=target_root)
            except Exception:
                inspection = None

        event_id = f"health_prediction_followup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_sha1_text(site_id + '|'.join(warnings))[:6]}"
        report_path = report_dir / f"{event_id}.md"
        lines = [
            "# 健康预测自动联动记录",
            "",
            f"- 联动时间：{created_at}",
            f"- 站点：{item.get('site_name', '-')}",
            f"- 分组：{item.get('group_name', '未分组') or '未分组'}",
            f"- 预测风险：{_to_float(item.get('predicted_risk_score', 0.0)):.1f}（{item.get('risk_level', '低')}）",
            f"- 风险变化：{_to_float(item.get('risk_delta', 0.0)):+.1f}",
            f"- 告警变化：{int(item.get('alert_delta', 0) or 0):+d}",
            "",
            "## 预测预警",
            *[f"- {warning}" for warning in warnings],
            "",
            "## 中文修复建议",
            *[f"- {suggestion}" for suggestion in (item.get('suggestions', []) or [])],
        ]
        if inspection is not None:
            lines.extend(
                [
                    "",
                    "## 预防性巡检任务",
                    f"- 巡检任务：{inspection.task_id}",
                    f"- 巡检状态：{inspection.status}",
                    f"- 巡检报告：{inspection.report_path}",
                ]
            )
        report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        record = MultiSiteHealthPredictionFollowupRecord(
            event_id=event_id,
            created_at=created_at,
            site_id=site_id,
            site_name=str(item.get("site_name", "") or site_id or "未命名站点"),
            group_name=str(item.get("group_name", "") or ""),
            risk_level=str(item.get("risk_level", "低") or "低"),
            predicted_risk_score=round(_to_float(item.get("predicted_risk_score", 0.0)), 2),
            warnings=warnings,
            suggestions=[str(text) for text in (item.get("suggestions", []) or [])],
            inspection_task_id=str(getattr(inspection, "task_id", "") or ""),
            inspection_report_path=str(getattr(inspection, "report_path", "") or ""),
            prediction_report_path=str(item.get("prediction_report_path", "") or ""),
            report_path=str(report_path),
            status="已生成预防性巡检任务" if inspection is not None else "已生成提醒记录",
        )
        produced.append(record)
        existing_keys.add(event_key)

    delivery_candidates = [*recovered, *produced]
    if delivery_candidates:
        followup_store.upsert_many(delivery_candidates)
        recovered_ids = {record.event_id for record in recovered}
        for record in delivery_candidates:
            _send_health_prediction_followup_notification(
                record,
                sender=notification_sender,
                notification_hub=notification_hub,
                force=record.event_id in recovered_ids,
                on_state_change=lambda updated, _state: followup_store.upsert(
                    updated
                ),
            )
    return produced

def generate_multi_site_health_trend_report(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    site_group: str = "",
    period_days: int = 7,
) -> MultiSiteHealthTrendBundle:
    """生成多站点健康趋势页使用的中文报告。"""

    root = _get_project_root(project_root)
    days = 30 if int(period_days or 7) >= 30 else 7
    snapshots = list_multi_site_health_snapshots(project_root=root)
    latest = snapshots[0] if snapshots else None
    today = datetime.now().strftime("%Y-%m-%d")
    if latest is None or not str(latest.recorded_at).startswith(today):
        record_multi_site_health_snapshot(project_root=root)
        snapshots = list_multi_site_health_snapshots(project_root=root)

    start_dt = datetime.now() - timedelta(days=days - 1)
    filtered: list[MultiSiteHealthSnapshotRecord] = []
    for item in snapshots:
        parsed = _parse_time(item.recorded_at)
        if parsed is None or parsed < start_dt:
            continue
        if site_id and item.site_id != site_id:
            continue
        if site_group and site_group not in {"全部站点", "全部分组"} and item.group_name != site_group:
            continue
        filtered.append(item)

    latest_per_day: dict[tuple[str, str], MultiSiteHealthSnapshotRecord] = {}
    for item in sorted(filtered, key=lambda value: value.recorded_at):
        key = (str(item.recorded_at)[:10], item.site_id)
        latest_per_day[key] = item
    points = [
        MultiSiteHealthTrendPoint(
            date_label=day,
            site_id=item.site_id,
            site_name=item.site_name,
            group_name=item.group_name,
            risk_score=item.risk_score,
            risk_level=item.risk_level,
            open_ticket_total=item.open_ticket_total,
            alert_total=item.alert_total,
            latest_stability_status=item.latest_stability_status,
        )
        for (day, _site_key), item in sorted(latest_per_day.items(), key=lambda pair: (pair[0][0], pair[1].site_name))
    ]
    daily_risks: dict[str, list[float]] = {}
    daily_alerts: dict[str, int] = {}
    latest_site_points: dict[str, MultiSiteHealthTrendPoint] = {}
    for item in points:
        daily_risks.setdefault(item.date_label, []).append(_to_float(item.risk_score))
        daily_alerts[item.date_label] = daily_alerts.get(item.date_label, 0) + int(item.alert_total or 0)
        latest_site_points[item.site_id] = item
    risk_trend = [(day, round(_average_values(values), 2)) for day, values in sorted(daily_risks.items())]
    alert_trend = [(day, int(total)) for day, total in sorted(daily_alerts.items())]
    top_risk_sites = [
        {
            "site_id": item.site_id,
            "site_name": item.site_name,
            "group_name": item.group_name,
            "risk_score": round(_to_float(item.risk_score), 2),
            "risk_level": item.risk_level,
            "alert_total": int(item.alert_total or 0),
        }
        for item in sorted(latest_site_points.values(), key=lambda point: (-_to_float(point.risk_score), point.site_name))[:10]
    ]
    alert_peak_days = [
        {"date_label": day, "alert_total": total}
        for day, total in sorted(daily_alerts.items(), key=lambda pair: (-pair[1], pair[0]))[:10]
    ]
    alert_calendar = [
        {"date_label": day, "alert_total": total, "risk_score": dict(risk_trend).get(day, 0.0)}
        for day, total in sorted(daily_alerts.items())
    ]
    predictions = generate_multi_site_health_predictions(
        project_root=root,
        site_group=site_group,
        period_days=days,
    )
    if site_id:
        predictions = [item for item in predictions if str(item.get("site_id", "")) == site_id]
    prediction_report_path = str(predictions[0].get("prediction_report_path", "")) if predictions else ""

    report_id = f"multi_site_health_{days}d_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _ops_center_dir(root) / "multi_site_health_trends"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 多站点健康趋势报告",
        "",
        f"- 生成时间：{_now_text()}",
        f"- 统计周期：近 {days} 天",
        f"- 站点筛选：{site_id or '全部站点'}",
        f"- 分组筛选：{site_group or '全部站点'}",
        f"- 采样点：{len(points)}",
        "",
        "## 预测预警",
    ]
    if predictions:
        for item in predictions[:10]:
            lines.append(
                f"- {item['site_name']}：预测风险 {item['predicted_risk_score']:.1f}（{item['risk_level']}），"
                f"预警：{'；'.join(item.get('warnings', []))}"
            )
    else:
        lines.append("- 暂无可用于预测的趋势数据。")
    lines.extend(
        [
            "",
        "## 趋势明细",
        ]
    )
    if points:
        for item in points:
            lines.append(
                f"- {item.date_label} | {item.site_name} | 风险 {item.risk_score:.1f} ({item.risk_level}) | "
                f"未闭环工单 {item.open_ticket_total} | 告警总量 {item.alert_total} | 稳定性 {item.latest_stability_status or '-'}"
            )
    else:
        lines.append("- 当前筛选下暂无趋势数据。")
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _write_json(
        json_path,
        {
            "report_id": report_id,
            "generated_at": _now_text(),
            "period_days": days,
            "site_id": site_id,
            "site_group": site_group,
            "risk_trend": risk_trend,
            "alert_trend": alert_trend,
            "top_risk_sites": top_risk_sites,
            "alert_peak_days": alert_peak_days,
            "alert_calendar": alert_calendar,
            "predictions": predictions,
            "prediction_report_path": prediction_report_path,
            "points": [asdict(item) for item in points],
        },
    )
    return MultiSiteHealthTrendBundle(
        report_id=report_id,
        generated_at=_now_text(),
        period_days=days,
        site_filter=site_id or site_group,
        point_count=len(points),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        risk_trend=risk_trend,
        alert_trend=alert_trend,
        top_risk_sites=top_risk_sites,
        alert_peak_days=alert_peak_days,
        alert_calendar=alert_calendar,
        predictions=predictions,
        prediction_report_path=prediction_report_path,
        points=points,
    )

def build_multi_site_topology_snapshot(
    *,
    project_root: str | Path | None = None,
    persist: bool = True,
) -> MultiSiteTopologySnapshot:
    """生成多站点运维地图/拓扑快照。"""

    root = _get_project_root(project_root)
    generated_at = _now_text()
    snapshot_id = f"multi_site_topology_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    sites = list_multi_site_registry_sites(project_root=root, enabled_only=False)
    overview = {item.site_id: item for item in build_multi_site_ops_overview(project_root=root, persist=False)}
    group_names = sorted({(_resolve_site_group_name(site) or "未分组") for site in sites}) or ["未分组"]
    nodes: list[MultiSiteTopologyNode] = []
    edges: list[MultiSiteTopologyEdge] = []

    for group_index, group_name in enumerate(group_names):
        group_sites = [site for site in sites if (_resolve_site_group_name(site) or "未分组") == group_name]
        group_risk = _average_values([_to_float(getattr(overview.get(site.site_id), "risk_score", 0.0)) for site in group_sites])
        nodes.append(
            MultiSiteTopologyNode(
                node_id=f"group_{_sha1_text(group_name)[:10]}",
                label=group_name,
                node_type="区域",
                group_name=group_name,
                status="有高风险" if group_risk >= 70 else "正常",
                risk_score=round(group_risk, 2),
                camera_total=sum(int(getattr(overview.get(site.site_id), "camera_total", 0) or 0) for site in group_sites),
                open_ticket_total=sum(int(getattr(overview.get(site.site_id), "open_ticket_total", 0) or 0) for site in group_sites),
                x=80 + group_index * 220,
                y=70,
            )
        )

    group_node_map = {node.group_name: node.node_id for node in nodes if node.node_type == "区域"}
    for site_index, site in enumerate(sites):
        group_name = _resolve_site_group_name(site) or "未分组"
        item = overview.get(site.site_id)
        status = "停用" if not bool(getattr(site, "enabled", True)) else getattr(item, "risk_level", "未采样") if item else "未采样"
        risk_score = _to_float(getattr(item, "risk_score", 0.0)) if item else 0.0
        camera_total = int(getattr(item, "camera_total", 0) or 0) if item else 0
        model_path = str(getattr(item, "latest_model", "") or "")
        nodes.append(
            MultiSiteTopologyNode(
                node_id=f"site_{site.site_id}",
                label=site.site_name,
                node_type="站点",
                group_name=group_name,
                status=status,
                risk_score=round(risk_score, 2),
                model_path=model_path,
                camera_total=camera_total,
                open_ticket_total=int(getattr(item, "open_ticket_total", 0) or 0) if item else 0,
                x=100 + (site_index % 4) * 210,
                y=180 + (site_index // 4) * 110,
            )
        )
        group_node_id = group_node_map.get(group_name)
        if group_node_id:
            edges.append(MultiSiteTopologyEdge(source_id=group_node_id, target_id=f"site_{site.site_id}", relation="包含", status=status))
        if camera_total:
            camera_node_id = f"camera_{site.site_id}"
            nodes.append(
                MultiSiteTopologyNode(
                    node_id=camera_node_id,
                    label=f"{site.site_name} 摄像头 x{camera_total}",
                    node_type="摄像头组",
                    group_name=group_name,
                    status=getattr(item, "latest_stability_status", "") if item else "未采样",
                    risk_score=round(risk_score, 2),
                    model_path=model_path,
                    camera_total=camera_total,
                    x=120 + (site_index % 4) * 210,
                    y=245 + (site_index // 4) * 110,
                )
            )
            edges.append(MultiSiteTopologyEdge(source_id=f"site_{site.site_id}", target_id=camera_node_id, relation="运行摄像头", status="已接入"))

    high_risk_count = sum(1 for node in nodes if node.node_type == "站点" and _to_float(node.risk_score) >= 70)
    report_dir = _ops_center_dir(root) / "multi_site_topology"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{snapshot_id}.md"
    json_path = report_dir / f"{snapshot_id}.json"
    lines = [
        "# 多站点运维地图/拓扑快照",
        "",
        f"- 生成时间：{generated_at}",
        f"- 区域数：{len(group_names)}",
        f"- 站点数：{len(sites)}",
        f"- 摄像头总数：{sum(node.camera_total for node in nodes if node.node_type == '站点')}",
        f"- 高风险站点：{high_risk_count}",
        "",
        "## 站点明细",
    ]
    for node in [item for item in nodes if item.node_type == "站点"]:
        lines.append(
            f"- {node.label}（{node.group_name}）：状态 {node.status}，风险 {node.risk_score:.1f}，"
            f"摄像头 {node.camera_total}，模型 {Path(node.model_path).name if node.model_path else '未配置'}"
        )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    snapshot = MultiSiteTopologySnapshot(
        snapshot_id=snapshot_id,
        generated_at=generated_at,
        site_count=len(sites),
        group_count=len(group_names),
        camera_total=sum(node.camera_total for node in nodes if node.node_type == "站点"),
        high_risk_count=high_risk_count,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        nodes=nodes,
        edges=edges,
    )
    _write_json(json_path, asdict(snapshot))
    if persist:
        rows = _read_list_payload(_multi_site_topology_path(root), "snapshots")
        rows.insert(0, asdict(snapshot))
        _write_list_payload(_multi_site_topology_path(root), "snapshots", rows[:100])
    return snapshot

def list_multi_site_topology_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteTopologySnapshot]:
    """读取多站点运维拓扑快照。"""

    records = _list_records_from_index(_multi_site_topology_path(project_root), "snapshots", MultiSiteTopologySnapshot)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records
