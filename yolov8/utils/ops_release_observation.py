"""Model release observation and rollback-link helpers."""

from __future__ import annotations

from yolov8.apps.notification_delivery import (
    NotificationDeliveryPolicy,
    apply_notification_delivery_state,
    dispatch_notification,
    notification_delivery_status,
    recover_stale_notification_delivery,
)
from yolov8.utils.ops_feature_hub_compat import (
    AlertTicketRecord,
    Any,
    ModelReleaseRecord,
    ModelReleaseObservationRecord,
    ModelReleaseObservationScheduleState,
    Path,
    StabilitySampleRecord,
    _OBSERVATION_WINDOWS,
    _average_values,
    _get_project_root,
    _list_records_from_index,
    _model_release_observation_path,
    _model_release_observation_schedule_path,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_json,
    _read_list_payload,
    _to_float,
    _upsert_model_rollback_approval,
    _write_json,
    _write_list_payload as _write_list_payload,
    asdict,
    create_alert_ticket,
    datetime,
    list_alert_tickets,
    list_model_release_records,
    list_stability_samples,
    timedelta,
)
from yolov8.utils.ops_notification_store import JsonListRecordStore

__all__ = [
    "list_model_release_observations",
    "evaluate_model_release_observation_windows",
    "get_model_release_observation_schedule_state",
    "run_due_model_release_observation_checks",
]

_COMPAT_NAMES = (
    "AlertTicketRecord",
    "Any",
    "ModelReleaseRecord",
    "ModelReleaseObservationRecord",
    "ModelReleaseObservationScheduleState",
    "Path",
    "StabilitySampleRecord",
    "_OBSERVATION_WINDOWS",
    "_average_values",
    "_get_project_root",
    "_list_records_from_index",
    "_model_release_observation_path",
    "_model_release_observation_schedule_path",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_json",
    "_read_list_payload",
    "_to_float",
    "_upsert_model_rollback_approval",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "create_alert_ticket",
    "datetime",
    "list_alert_tickets",
    "list_model_release_records",
    "list_stability_samples",
    "timedelta",
)

def list_model_release_observations(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    limit: int | None = None,
) -> list[ModelReleaseObservationRecord]:
    """读取模型发布后观察窗口评估记录。"""

    records = _list_records_from_index(
        _model_release_observation_path(project_root),
        "observations",
        ModelReleaseObservationRecord,
    )
    if release_id:
        records = [item for item in records if item.release_id == release_id]
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records

def _count_records_between(records: list[Any], time_attr: str, start_at: datetime, end_at: datetime) -> int:
    count = 0
    for item in records:
        item_time = _parse_time(str(getattr(item, time_attr, "") or ""))
        if item_time is not None and start_at <= item_time <= end_at:
            count += 1
    return count

def _avg_sample_fps_between(samples: list[StabilitySampleRecord], start_at: datetime, end_at: datetime) -> float:
    values: list[float] = []
    for sample in samples:
        sample_time = _parse_time(sample.sampled_at)
        fps = _to_float(sample.fps)
        if sample_time is not None and start_at <= sample_time <= end_at and fps > 0:
            values.append(fps)
    return _average_values(values)

def _should_link_release_observation(record: ModelReleaseObservationRecord) -> bool:
    if record.status != "已完成":
        return False
    text = f"{record.verdict}\n" + "\n".join(record.suggestions)
    keywords = (
        "建议回滚",
        "建议降级",
        "回滚或降级",
        "扩大复核",
        "回滚建议",
    )
    return any(keyword in text for keyword in keywords)

def _send_release_observation_notification(
    record: ModelReleaseObservationRecord,
    sender=None,
    *,
    notification_hub=None,
    on_state_change=None,
    force: bool = False,
) -> bool:
    message = (
        f"上线观察高风险提醒：{record.window_label}\n"
        f"模型：{record.model_path or '未记录'}\n"
        f"结论：{record.verdict}\n"
        f"建议：{'；'.join(record.suggestions) or '请进入运维闭环中心查看详情。'}"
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
            "rule_id": record.observation_id,
            "force": force,
            "rule_name": f"上线观察高风险-{record.window_label}",
            "triggered_at": record.generated_at,
            "matched_classes": record.model_path or record.release_id,
            "clip_path": record.report_path or record.verdict,
        },
        on_state_change=_state_changed,
    )
    return state.dispatch_accepted


def _write_release_observation_report(record: ModelReleaseObservationRecord) -> None:
    lines = [
        f"# 模型发布观察窗口报告（{record.window_label}）",
        "",
        f"- 生成时间：{record.generated_at}",
        f"- 发布记录：{record.release_id}",
        f"- 模型：{record.model_path}",
        f"- 发布时间：{record.release_at}",
        f"- 窗口状态：{record.status}",
        f"- 观察结论：{record.verdict}",
        f"- 通知状态：{notification_delivery_status(record)}",
        f"- 工单编号：{record.ticket_id or '未生成'}",
        f"- 回滚审批：{record.rollback_status or '未创建'}",
        f"- 回滚目标：{record.rollback_target_model or '无'}",
    ]
    if record.notification_error:
        lines.append(f"- 通知错误：{record.notification_error}")
    lines.extend(
        [
            "",
            "## 指标对比",
            f"- 发布前平均 FPS：{record.before_fps:.2f}",
            f"- 发布后平均 FPS：{record.after_fps:.2f}",
            f"- 发布前告警/工单：{record.before_alerts}",
            f"- 发布后告警/工单：{record.after_alerts}",
            "",
            "## 中文建议",
            *[f"- {item}" for item in record.suggestions],
        ]
    )
    Path(record.report_path).write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )

def _create_release_observation_ticket(
    record: ModelReleaseObservationRecord,
    *,
    project_root: str | Path | None = None,
) -> AlertTicketRecord:
    note = "\n".join(
        [
            f"上线观察结论：{record.verdict}",
            f"建议：{'；'.join(record.suggestions) or '请进入运维闭环中心查看详情。'}",
            f"观察窗口：{record.window_label}",
            f"报告：{record.report_path}",
        ]
    )
    return create_alert_ticket(
        {
            "id": record.observation_id,
            "rule_name": f"上线观察-{record.window_label}",
            "matched_classes": record.model_path or record.release_id or "模型发布观察",
            "matched_count": 2,
            "clip_path": record.report_path,
            "actions_executed": "系统已自动生成回滚建议工单，请尽快复核。",
        },
        project_root=project_root,
        note=note,
    )

def _link_release_rollback_approval(
    *,
    root: Path,
    release: ModelReleaseRecord,
    record: ModelReleaseObservationRecord,
) -> None:
    approval = _upsert_model_rollback_approval(
        project_root=root,
        release=release,
        observation=record,
    )
    if approval is not None:
        record.rollback_approval_id = approval.approval_id
        record.rollback_status = approval.status
        record.rollback_target_model = approval.rollback_target_model
    elif release.previous_model_path:
        record.rollback_status = "待人工确认"
        record.rollback_target_model = release.previous_model_path
    else:
        record.rollback_status = "无可回滚版本"

def evaluate_model_release_observation_windows(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    now: datetime | None = None,
    notification_sender=None,
    notification_hub=None,
    config=None,
) -> list[ModelReleaseObservationRecord]:
    """评估模型发布后的 30 分钟、2 小时、24 小时观察窗口，自动给出回滚建议。"""

    root = _get_project_root(project_root)
    now_dt = now or datetime.now()
    policy = NotificationDeliveryPolicy.from_config(config)
    releases = list_model_release_records(project_root=root)
    if release_id:
        releases = [item for item in releases if item.release_id == release_id]
    samples = list_stability_samples(project_root=root, limit=2000)
    tickets = list_alert_tickets(project_root=root)
    report_dir = _ops_center_dir(root) / "model_release_observations"
    report_dir.mkdir(parents=True, exist_ok=True)

    existing_rows = _read_list_payload(_model_release_observation_path(root), "observations")
    row_map = {
        str(row.get("observation_id", "")): row
        for row in existing_rows
        if isinstance(row, dict)
    }
    observation_store = JsonListRecordStore(
        path=_model_release_observation_path(root),
        collection="observations",
        id_field="observation_id",
        limit=500,
        sort_field="generated_at",
    )
    produced: list[ModelReleaseObservationRecord] = []
    notification_candidates: list[tuple[ModelReleaseObservationRecord, bool]] = []
    for release in releases[:20]:
        release_time = _parse_time(release.released_at)
        if release_time is None:
            continue
        for window_key, window_label, delta in _OBSERVATION_WINDOWS:
            observation_id = f"observe_{release.release_id}_{window_key}"
            window_end = release_time + delta
            baseline_start = release_time - delta
            observed_end = min(now_dt, window_end)
            existing_row = row_map.get(observation_id, {})
            before_fps = _avg_sample_fps_between(samples, baseline_start, release_time)
            after_fps = _avg_sample_fps_between(samples, release_time, observed_end)
            before_alerts = _count_records_between(tickets, "created_at", baseline_start, release_time)
            after_alerts = _count_records_between(tickets, "created_at", release_time, observed_end)
            status = "观察中" if now_dt < window_end else "已完成"
            suggestions: list[str] = []
            if after_fps <= 0:
                verdict = "观察样本不足，暂不建议做发布结论。"
                suggestions.append("请保持运行守护采样和生产告警记录，窗口结束后重新评估。")
            elif status == "观察中":
                verdict = f"{window_label}观察窗口尚未结束，建议继续观察。"
                suggestions.append("窗口未结束前不建议贸然回滚，除非告警明显激增或 FPS 明显跌落。")
            elif before_fps and after_fps + 1.0 < before_fps:
                verdict = "上线后 FPS 明显下降，建议回滚或降级模型。"
                suggestions.append("请对比发布前后推理耗时、摄像头流和 CUDA 资源占用。")
            elif after_alerts > before_alerts + 1:
                verdict = "上线后告警/工单增加，建议回滚或扩大复核。"
                suggestions.append("请抽样复核新增告警截图，确认是否为误报或数据集覆盖不足。")
            elif before_fps and after_fps >= before_fps and after_alerts <= before_alerts:
                verdict = "上线后表现稳定，可考虑标记为稳定版本。"
                suggestions.append("建议继续保留 24 小时观察窗口，并归档本次发布记录。")
            else:
                verdict = "上线后基本稳定，建议继续观察。"
                suggestions.append("建议结合三方关联分析和现场告警复盘再决定是否扩大灰度范围。")

            report_path = report_dir / f"{observation_id}.md"
            record = ModelReleaseObservationRecord(
                observation_id=observation_id,
                release_id=release.release_id,
                window_key=window_key,
                window_label=window_label,
                generated_at=_now_text(now_dt),
                release_at=release.released_at,
                model_path=release.model_path,
                status=status,
                verdict=verdict,
                before_fps=round(before_fps, 2),
                after_fps=round(after_fps, 2),
                before_alerts=before_alerts,
                after_alerts=after_alerts,
                ticket_id=str(existing_row.get("ticket_id", "") or ""),
                notification_dispatch_accepted=bool(
                    existing_row.get("notification_dispatch_accepted", False)
                ),
                notification_pending=bool(
                    existing_row.get("notification_pending", False)
                ),
                notification_sent=bool(existing_row.get("notification_sent", False)),
                notification_channel_results=dict(
                    existing_row.get("notification_channel_results", {})
                )
                if isinstance(existing_row.get("notification_channel_results"), dict)
                else {},
                notification_error=str(
                    existing_row.get("notification_error", "") or ""
                ),
                notification_completed_at=str(
                    existing_row.get("notification_completed_at", "") or ""
                ),
                notification_attempt_id=str(
                    existing_row.get("notification_attempt_id", "") or ""
                ),
                notification_attempt_started_at=str(
                    existing_row.get("notification_attempt_started_at", "") or ""
                ),
                rollback_approval_id=str(existing_row.get("rollback_approval_id", "") or ""),
                rollback_status=str(existing_row.get("rollback_status", "") or ""),
                rollback_target_model=str(existing_row.get("rollback_target_model", "") or ""),
                suggestions=suggestions,
                report_path=str(report_path),
            )
            stale_pending_recovered = recover_stale_notification_delivery(
                record,
                policy=policy,
                now=now_dt,
            )
            if _should_link_release_observation(record):
                if not record.ticket_id:
                    ticket = _create_release_observation_ticket(record, project_root=root)
                    record.ticket_id = ticket.ticket_id
                if not record.notification_sent and not record.notification_pending:
                    notification_candidates.append(
                        (record, stale_pending_recovered)
                    )
                _link_release_rollback_approval(root=root, release=release, record=record)
            _write_release_observation_report(record)
            row_map[observation_id] = asdict(record)
            produced.append(record)

    observation_store.upsert_many(produced)
    for record, force in notification_candidates:
        def _persist_notification(updated, _state) -> None:
            observation_store.upsert(updated)
            _write_release_observation_report(updated)

        _send_release_observation_notification(
            record,
            sender=notification_sender,
            notification_hub=notification_hub,
            force=force,
            on_state_change=_persist_notification,
        )
    return produced

def get_model_release_observation_schedule_state(
    *,
    project_root: str | Path | None = None,
) -> ModelReleaseObservationScheduleState:
    """读取上线观察窗口后台调度状态。"""

    payload = _read_json(_model_release_observation_schedule_path(project_root), {})
    if isinstance(payload, dict) and payload.get("scheduler_id"):
        try:
            return ModelReleaseObservationScheduleState(**payload)
        except TypeError:
            pass
    return ModelReleaseObservationScheduleState(scheduler_id="model_release_observation")

def run_due_model_release_observation_checks(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    min_interval_minutes: int = 10,
) -> list[ModelReleaseObservationRecord]:
    """后台定时评估上线观察窗口，避免 GUI 只能靠手动点击刷新。"""

    root = _get_project_root(project_root)
    now_dt = now or datetime.now()
    state = get_model_release_observation_schedule_state(project_root=root)
    last_dt = _parse_time(state.last_run_at)
    interval = timedelta(minutes=max(int(min_interval_minutes or 10), 1))
    if last_dt is not None and now_dt < last_dt + interval:
        return []

    produced = evaluate_model_release_observation_windows(project_root=root, now=now_dt)
    next_run = now_dt + interval
    new_state = ModelReleaseObservationScheduleState(
        scheduler_id="model_release_observation",
        last_run_at=_now_text(now_dt),
        next_run_at=_now_text(next_run),
        produced_count=len(produced),
        status="已评估" if produced else "暂无可评估发布",
    )
    _write_json(_model_release_observation_schedule_path(root), asdict(new_state))
    return produced
