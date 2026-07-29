"""Runtime guard, field-inspection, and log-anomaly helpers."""

# Names listed in _COMPAT_NAMES remain patchable on this split implementation.
# ruff: noqa: F401

from __future__ import annotations

import csv
import logging
import threading

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    FieldInspectionTaskRecord,
    LogAnomalyReport,
    ModelReleaseRecord,
    Path,
    RuntimeGuardAlertEvent,
    StabilitySampleRecord,
    _FIELD_INSPECTION_TASK_FILE,
    _LOG_ANOMALY_FILE,
    _RUNTIME_GUARD_EVENT_FILE,
    _average_values,
    _get_project_root,
    _list_records_from_index,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _sha1_text,
    _sort_time_key,
    _to_float,
    _to_int,
    _write_json,
    _write_list_payload,
    asdict,
    create_alert_ticket,
    datetime,
    json,
    list_camera_inference_policies,
    list_alert_tickets,
    list_field_acceptance_reports,
    list_model_release_records,
    list_site_backup_records,
    list_stability_samples,
    list_unified_models,
    list_validation_report_records,
    run_operation_gate_check,
    to_unified_relative_path,
    verify_site_backup_package,
    update_alert_ticket,
)
from yolov8.utils.ops_operator import resolve_ops_operator
from yolov8.utils.runtime_guard_alert_policy import (
    RuntimeGuardAlertPolicy,
    RuntimeGuardNotificationRetryPolicy,
    evaluate_runtime_guard_trends,
    select_runtime_guard_dead_letter_route,
)
from yolov8.utils.runtime_guard_notification_service import (
    build_runtime_guard_alert_summary,
    build_runtime_guard_delivery_summary,
    build_runtime_guard_notification_health,
    select_runtime_guard_notification_retry_candidates,
    select_runtime_guard_retry_channels,
)
from yolov8.utils.ops_feature_hub_records_runtime import (
    RuntimeGuardNotificationDeliveryRecord,
)
from yolov8.utils.runtime_guard_delivery_store import (
    append_runtime_guard_notification_delivery,
    list_runtime_guard_notification_deliveries,
)
from yolov8.utils.runtime_guard_delivery_maintenance import (
    list_runtime_guard_delivery_backups,
    list_runtime_guard_delivery_recovery_audits,
    maintain_runtime_guard_delivery_database,
    preview_runtime_guard_delivery_backup,
    restore_runtime_guard_delivery_backup,
)

logger = logging.getLogger(__name__)

__all__ = [
    "list_runtime_guard_alert_events",
    "run_field_inspection_template",
    "list_field_inspection_tasks",
    "classify_log_anomalies",
    "list_log_anomaly_reports",
    "list_runtime_guard_notification_dead_letters",
    "list_runtime_guard_notification_deliveries",
    "list_runtime_guard_delivery_backups",
    "list_runtime_guard_delivery_recovery_audits",
    "maintain_runtime_guard_delivery_database",
    "link_runtime_guard_alerts",
    "update_runtime_guard_alert_event",
    "bulk_update_runtime_guard_alert_events",
    "export_runtime_guard_alert_audit",
    "probe_runtime_guard_notification_channels",
    "preview_runtime_guard_delivery_backup",
    "record_runtime_guard_notification_delivery_result",
    "requeue_runtime_guard_notification_dead_letter",
    "retry_pending_runtime_guard_notifications",
    "retry_runtime_guard_alert_notification",
    "restore_runtime_guard_delivery_backup",
    "summarize_runtime_guard_alerts",
]

_COMPAT_NAMES = (
    "Any",
    "FieldInspectionTaskRecord",
    "LogAnomalyReport",
    "ModelReleaseRecord",
    "Path",
    "RuntimeGuardAlertEvent",
    "StabilitySampleRecord",
    "_FIELD_INSPECTION_TASK_FILE",
    "_LOG_ANOMALY_FILE",
    "_RUNTIME_GUARD_EVENT_FILE",
    "_average_values",
    "_get_project_root",
    "_list_records_from_index",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_sha1_text",
    "_sort_time_key",
    "_to_float",
    "_to_int",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "create_alert_ticket",
    "datetime",
    "json",
    "list_camera_inference_policies",
    "list_alert_tickets",
    "list_field_acceptance_reports",
    "list_model_release_records",
    "list_site_backup_records",
    "list_stability_samples",
    "list_unified_models",
    "list_validation_report_records",
    "run_operation_gate_check",
    "to_unified_relative_path",
    "verify_site_backup_package",
    "update_alert_ticket",
)

_RUNTIME_GUARD_EVENT_LOCK = threading.RLock()


def _runtime_guard_event_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _RUNTIME_GUARD_EVENT_FILE


def _field_inspection_task_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _FIELD_INSPECTION_TASK_FILE


def _log_anomaly_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _LOG_ANOMALY_FILE


def _send_runtime_guard_notification(
    event: RuntimeGuardAlertEvent,
    sender=None,
    *,
    config: Any = None,
    force: bool = False,
    channels: tuple[str, ...] | None = None,
    on_complete=None,
    notification_hub=None,
) -> tuple[bool, str]:
    message = (
        f"运行守护告警：{event.summary}\n"
        f"级别：{event.severity}\n"
        f"详情：{event.details}\n"
        f"处置建议：{'；'.join(event.suggestions) or '请进入运行守护中心查看详情。'}"
    )
    try:
        if callable(sender):
            result = sender(message)
            if isinstance(result, dict):
                channel_results = {str(name): value if value is None else bool(value) for name, value in result.items()}
            else:
                target_channels = channels or ("custom",)
                channel_results = {name: result is not False for name in target_channels}
            if callable(on_complete):
                on_complete(channel_results)
            return True, ""
        else:
            if notification_hub is None:
                from yolov8.core.notification_hub import NotificationHub

                notification_hub = NotificationHub.instance(config)
            hub = notification_hub
            readiness = hub.channel_readiness()
            selected = channels or tuple(name for name, value in readiness.items() if value is not None)
            if not selected or not any(readiness.get(name) is True for name in selected):
                reason = "已启用的通知通道配置不完整" if any(value is False for value in readiness.values()) else "未启用通知通道"
                return False, reason
            accepted = hub.send(
                rule_id=event.event_id,
                force=force,
                channels=selected,
                on_complete=on_complete,
                rule_name="运行守护告警联动",
                triggered_at=event.created_at,
                matched_classes=event.category,
                clip_path=event.details or "运行守护中心",
            )
            if not accepted:
                return False, "通知投递被通道节流或发送器拒绝"
        return True, ""
    except Exception as exc:
        return False, f"通知发送失败：{exc}"


def _mark_runtime_guard_notification_dispatched(
    event_id: str,
    *,
    project_root: str | Path | None = None,
) -> RuntimeGuardAlertEvent:
    path = _runtime_guard_event_path(project_root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or str(row.get("event_id", "")) != str(event_id):
                continue
            event = RuntimeGuardAlertEvent(**row)
            event.notification_dispatch_accepted = True
            rows[index] = asdict(event)
            _write_list_payload(path, "events", rows)
            return event
    raise ValueError(f"未找到运行守护告警事件: {event_id}")


def record_runtime_guard_notification_delivery_result(
    event_id: str,
    channel_results: dict[str, bool | None],
    *,
    project_root: str | Path | None = None,
    completed_at: datetime | None = None,
    dispatch_accepted: bool = True,
    error: str = "",
    attempt_number: int | None = None,
    config: Any = None,
) -> RuntimeGuardAlertEvent:
    """Merge delivery results, append history, and escalate new dead letters."""
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    completed_dt = completed_at or datetime.now()
    completed_text = _now_text(completed_dt)
    result_error = str(getattr(channel_results, "error", "") or "").strip()
    error = str(error or result_error).strip()
    channel_latency_ms = {}
    for name, value in dict(getattr(channel_results, "channel_latency_ms", {}) or {}).items():
        try:
            latency = max(float(value), 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        channel_latency_ms[str(name or "").strip().lower()] = round(latency, 1)
    normalized_results = {
        str(name or "").strip().lower(): value if value is None else bool(value)
        for name, value in dict(channel_results or {}).items()
        if str(name or "").strip()
    }
    path = _runtime_guard_event_path(project_root)
    became_dead_letter = False
    recovered_escalation = False
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or str(row.get("event_id", "")) != str(event_id):
                continue
            event = RuntimeGuardAlertEvent(**row)
            if (
                attempt_number is not None
                and int(attempt_number) != event.notification_attempt_count
            ):
                logger.warning(
                    "Ignoring stale notification callback: event=%s callback_attempt=%s current_attempt=%s",
                    event_id,
                    attempt_number,
                    event.notification_attempt_count,
                )
                return event
            merged_results = dict(event.notification_channel_results or {})
            merged_results.update(normalized_results)
            delivery_values = [value for value in merged_results.values() if value is not None]
            failed_channels = sorted(name for name, value in merged_results.items() if value is False)
            event.notification_channel_results = merged_results
            event.notification_failed_channels = failed_channels
            event.notification_dispatch_accepted = bool(event.notification_dispatch_accepted or dispatch_accepted)
            event.notification_pending = False
            event.notification_pending_channels = []
            event.notification_sent = bool(delivery_values) and not failed_channels
            if event.notification_sent:
                event.notification_delivered_at = completed_text
                event.notification_error = ""
                event.notification_dead_letter = False
                event.notification_dead_letter_at = ""
                if event.notification_escalation_ticket_id and not event.notification_escalation_recovered_at:
                    event.notification_escalation_recovered_at = completed_text
                    recovered_escalation = True
            else:
                event.notification_delivered_at = ""
                event.notification_error = str(error or "").strip() or (
                    f"通道发送失败：{', '.join(failed_channels)}" if failed_channels else "通知未完成送达"
                )
                exhausted = bool(failed_channels) and all(
                    int(
                        event.notification_channel_attempts.get(
                            channel,
                            event.notification_attempt_count,
                        )
                        or 0
                    )
                    >= policy.max_attempts
                    for channel in failed_channels
                )
                became_dead_letter = exhausted and not event.notification_dead_letter
                event.notification_dead_letter = exhausted
                if became_dead_letter:
                    event.notification_dead_letter_at = completed_text
                    event.notification_dead_letter_cycle = max(
                        event.notification_requeue_count + 1,
                        1,
                    )
            rows[index] = asdict(event)
            _write_list_payload(path, "events", rows)
            break
        else:
            raise ValueError(f"未找到运行守护告警事件: {event_id}")

    escalation_error = ""
    if became_dead_letter and policy.dead_letter_escalation_enabled:
        try:
            event = _escalate_runtime_guard_notification_dead_letter(
                event,
                policy,
                project_root=project_root,
                escalated_at=completed_dt,
            )
        except Exception as exc:
            escalation_error = f"死信升级失败：{exc}"
    elif recovered_escalation:
        try:
            _recover_runtime_guard_notification_escalation(
                event,
                policy,
                project_root=project_root,
            )
        except Exception as exc:
            escalation_error = f"升级恢复同步失败：{exc}"

    attempted_dt = _parse_time(event.last_notification_attempt_at) or completed_dt
    latency_ms = max((completed_dt - attempted_dt).total_seconds() * 1000.0, 0.0)
    result_values = [value for value in normalized_results.values() if value is not None]
    if event.notification_dead_letter:
        delivery_status = "dead_letter"
    elif result_values and all(value is True for value in result_values):
        delivery_status = "success"
    elif any(value is True for value in result_values):
        delivery_status = "partial"
    else:
        delivery_status = "failed"
    delivery_id = (
        "guard_delivery_"
        + _sha1_text(
            "|".join(
                [
                    event.event_id,
                    str(event.notification_attempt_count),
                    event.last_notification_attempt_at,
                    json.dumps(normalized_results, ensure_ascii=False, sort_keys=True),
                ]
            )
        )[:16]
    )
    delivery = RuntimeGuardNotificationDeliveryRecord(
        delivery_id=delivery_id,
        event_id=event.event_id,
        attempt_number=event.notification_attempt_count,
        attempted_at=event.last_notification_attempt_at,
        completed_at=completed_text,
        latency_ms=round(latency_ms, 1),
        status=delivery_status,
        channels=list(normalized_results),
        channel_results=normalized_results,
        channel_latency_ms=channel_latency_ms,
        failed_channels=[name for name, value in normalized_results.items() if value is False],
        sla_ms=policy.delivery_sla_ms,
        sla_breached=(
            latency_ms > policy.delivery_sla_ms
            or any(value > policy.delivery_sla_ms for value in channel_latency_ms.values())
        ),
        error="；".join(item for item in (event.notification_error, escalation_error) if item),
        dead_letter=event.notification_dead_letter,
        escalation_ticket_id=event.notification_escalation_ticket_id,
        escalation_level=event.notification_escalation_level,
        escalation_assignee=event.notification_escalation_assignee,
    )
    append_runtime_guard_notification_delivery(
        delivery,
        project_root=project_root,
        history_limit=policy.delivery_history_limit,
        config=config,
    )
    return event


def _escalate_runtime_guard_notification_dead_letter(
    event: RuntimeGuardAlertEvent,
    policy: RuntimeGuardNotificationRetryPolicy,
    *,
    project_root: str | Path | None = None,
    escalated_at: datetime | None = None,
) -> RuntimeGuardAlertEvent:
    escalated_text = _now_text(escalated_at or datetime.now())
    route = select_runtime_guard_dead_letter_route(event, policy)
    tickets = {ticket.ticket_id: ticket for ticket in list_alert_tickets(project_root=project_root)}
    ticket = tickets.get(event.notification_escalation_ticket_id or event.ticket_id)
    assignee = (
        route.assignee
        or (str(getattr(ticket, "assignee", "") or "").strip() if ticket is not None else "")
        or resolve_ops_operator()
    )
    note = (
        f"运行守护通知进入第 {event.notification_dead_letter_cycle or 1} 次死信："
        f"失败通道 {', '.join(event.notification_failed_channels) or '-'}；"
        f"升级 L{route.escalation_level}，负责人 {assignee}"
    )
    if ticket is not None:
        merged_note = "；".join(item for item in (str(ticket.note or ""), note) if item)
        escalated = update_alert_ticket(
            ticket.ticket_id,
            status="处理中",
            project_root=project_root,
            assignee=assignee,
            note=merged_note,
            sla_status=policy.dead_letter_sla_status,
            escalation_level=route.escalation_level,
            escalated_at=escalated_text,
        )
    else:
        escalated = create_alert_ticket(
            {
                "id": f"{event.event_id}_notification_dead_letter",
                "rule_name": "运行守护通知死信升级",
                "matched_classes": event.category,
                "matched_count": 2,
                "clip_path": event.details,
                "sla_status": policy.dead_letter_sla_status,
            },
            project_root=project_root,
            assignee=assignee,
            note=note,
        )
        escalated = update_alert_ticket(
            escalated.ticket_id,
            status="处理中",
            project_root=project_root,
            assignee=assignee,
            sla_status=policy.dead_letter_sla_status,
            escalation_level=route.escalation_level,
            escalated_at=escalated_text,
        )

    path = _runtime_guard_event_path(project_root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or str(row.get("event_id", "")) != event.event_id:
                continue
            row["notification_escalation_ticket_id"] = escalated.ticket_id
            row["notification_escalation_level"] = route.escalation_level
            row["notification_escalation_assignee"] = assignee
            rows[index] = row
            _write_list_payload(path, "events", rows)
            return RuntimeGuardAlertEvent(**row)
    return event


def _recover_runtime_guard_notification_escalation(
    event: RuntimeGuardAlertEvent,
    policy: RuntimeGuardNotificationRetryPolicy,
    *,
    project_root: str | Path | None = None,
) -> None:
    tickets = {ticket.ticket_id: ticket for ticket in list_alert_tickets(project_root=project_root)}
    ticket = tickets.get(event.notification_escalation_ticket_id)
    if ticket is None:
        return
    note = "；".join(
        item
        for item in (
            str(ticket.note or ""),
            f"运行守护通知已恢复送达：{event.notification_delivered_at}",
        )
        if item
    )
    update_alert_ticket(
        ticket.ticket_id,
        status=ticket.status,
        project_root=project_root,
        note=note,
        sla_status=policy.delivery_recovered_sla_status,
    )


def _prepare_runtime_guard_notification_attempt(
    event_id: str,
    channels: tuple[str, ...],
    *,
    project_root: str | Path | None = None,
    attempted_at: datetime | None = None,
) -> RuntimeGuardAlertEvent:
    attempt_at = attempted_at or datetime.now()
    path = _runtime_guard_event_path(project_root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or str(row.get("event_id", "")) != str(event_id):
                continue
            event = RuntimeGuardAlertEvent(**row)
            channel_attempts = dict(event.notification_channel_attempts or {})
            legacy_attempts = event.notification_attempt_count if not channel_attempts else 0
            for channel in channels:
                channel_attempts[channel] = int(channel_attempts.get(channel, legacy_attempts) or 0) + 1
            event.notification_channel_attempts = channel_attempts
            event.notification_attempt_count += 1
            event.last_notification_attempt_at = _now_text(attempt_at)
            event.notification_pending = True
            event.notification_pending_channels = list(channels)
            rows[index] = asdict(event)
            _write_list_payload(path, "events", rows)
            return event
    raise ValueError(f"未找到运行守护告警事件: {event_id}")


def _get_runtime_guard_alert_event(
    event_id: str,
    *,
    project_root: str | Path | None = None,
) -> RuntimeGuardAlertEvent:
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(_runtime_guard_event_path(project_root), "events")
        for row in rows:
            if isinstance(row, dict) and str(row.get("event_id", "")) == str(event_id):
                return RuntimeGuardAlertEvent(**row)
    raise ValueError(f"未找到运行守护告警事件: {event_id}")


def list_runtime_guard_alert_events(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
    status: str | None = None,
) -> list[RuntimeGuardAlertEvent]:
    """读取运行守护告警联动记录。"""

    with _RUNTIME_GUARD_EVENT_LOCK:
        records = _list_records_from_index(
            _runtime_guard_event_path(project_root),
            "events",
            RuntimeGuardAlertEvent,
        )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    status_text = str(status or "").strip()
    if status_text and status_text not in {"全部", "all"}:
        records = [item for item in records if item.status == status_text]
    return records[:limit] if limit else records


def list_runtime_guard_notification_dead_letters(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[RuntimeGuardAlertEvent]:
    """List unresolved notification dead letters newest first."""
    records = [
        event for event in list_runtime_guard_alert_events(project_root=project_root) if event.notification_dead_letter
    ]
    return records[:limit] if limit else records


def requeue_runtime_guard_notification_dead_letter(
    event_id: str,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    operator: str = "",
    note: str = "",
    now: datetime | None = None,
) -> RuntimeGuardAlertEvent:
    """Reset failed-channel attempt budgets for one explicit dead-letter replay."""
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    operator_text = str(operator or resolve_ops_operator()).strip() or "系统操作员"
    requeued_at = _now_text(now or datetime.now())
    path = _runtime_guard_event_path(project_root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or str(row.get("event_id", "")) != str(event_id):
                continue
            event = RuntimeGuardAlertEvent(**row)
            if not event.notification_dead_letter:
                raise ValueError("该通知不在死信队列中")
            failed_channels = list(event.notification_failed_channels or [])
            channel_attempts = dict(event.notification_channel_attempts or {})
            for channel in failed_channels:
                channel_attempts[channel] = 0
            event.notification_channel_attempts = channel_attempts
            event.notification_dead_letter = False
            event.notification_dead_letter_at = ""
            event.notification_pending = False
            event.notification_pending_channels = []
            event.last_notification_attempt_at = ""
            event.notification_requeue_count += 1
            event.notification_last_requeued_at = requeued_at
            event.notification_last_requeued_by = operator_text
            event.notification_error = "死信已重新入队，等待人工投递"
            rows[index] = asdict(event)
            _write_list_payload(path, "events", rows)
            break
        else:
            raise ValueError(f"未找到运行守护告警事件: {event_id}")

    ticket_id = event.notification_escalation_ticket_id or event.ticket_id
    if ticket_id:
        tickets = {ticket.ticket_id: ticket for ticket in list_alert_tickets(project_root=project_root)}
        ticket = tickets.get(ticket_id)
        if ticket is not None:
            requeue_note = f"运行守护通知死信已由 {operator_text}重新入队"
            if note:
                requeue_note += f"：{str(note).strip()}"
            merged_note = "；".join(item for item in (str(ticket.note or ""), requeue_note) if item)
            update_alert_ticket(
                ticket.ticket_id,
                status="处理中",
                project_root=project_root,
                assignee=operator_text,
                note=merged_note,
                sla_status=policy.dead_letter_requeue_sla_status,
            )
    return event


def _latest_model_path_for_ops(root: Path) -> str:
    releases = list_model_release_records(project_root=root)
    if releases:
        return releases[0].model_path
    models = list_unified_models(project_root=root)
    if models:
        return models[0].relative_path
    weights_dir = root / "yolov8" / "weights"
    candidates = sorted(weights_dir.glob("*.pt"), key=lambda item: item.stat().st_mtime, reverse=True)
    return to_unified_relative_path(candidates[0], root) if candidates else ""


def _check_project_health_item(root: Path) -> dict[str, Any]:
    try:
        from yolov8.utils.health_check import collect_project_health, summarize_results

        results = collect_project_health(root)
        summary = summarize_results(results)
        fail = int(summary.get("fail", 0) or 0)
        warn = int(summary.get("warn", 0) or 0)
        status = "未通过" if fail else ("提醒" if warn else "通过")
        detail = f"异常 {fail} 项，提醒 {warn} 项"
    except Exception as exc:
        status = "提醒"
        detail = f"未能读取健康中心：{exc}"
    return {"name": "项目健康中心预检", "status": status, "detail": detail}


def _build_field_template_items(template_key: str, root: Path) -> tuple[str, list[dict[str, Any]]]:
    template_name = {
        "delivery": "交付前检查清单",
        "model_switch": "换模型前检查清单",
        "camera_enable": "启用摄像头前检查清单",
        "backup_restore": "恢复备份前检查清单",
    }.get(template_key, "交付前检查清单")
    items: list[dict[str, Any]] = [_check_project_health_item(root)]

    latest_model = _latest_model_path_for_ops(root)
    backups = list_site_backup_records(project_root=root)
    validation_reports = list_validation_report_records(project_root=root, limit=20)
    stability_samples = list_stability_samples(project_root=root, limit=10)
    policies = list_camera_inference_policies(project_root=root)

    def add(name: str, ok: bool, detail: str, warn_only: bool = False) -> None:
        if ok:
            status = "通过"
        elif warn_only:
            status = "提醒"
        else:
            status = "未通过"
        items.append({"name": name, "status": status, "detail": detail})

    if template_key == "model_switch":
        add("待切换模型存在", bool(latest_model), latest_model or "未找到统一模型目录中的 .pt 模型")
        add("模型验证报告已留档", bool(validation_reports), "验证报告中心已有记录" if validation_reports else "未发现验证报告")
        if latest_model:
            gate = run_operation_gate_check("model_default_switch", project_root=root, model_path=latest_model)
            add("默认模型切换门禁", gate.allowed, gate.summary)
    elif template_key == "camera_enable":
        enabled_policies = [item for item in policies if item.enabled]
        add("摄像头策略已配置", bool(enabled_policies), f"已启用策略 {len(enabled_policies)} 条")
        missing_source = [item.camera_label or item.camera_id for item in enabled_policies if not item.source]
        add("启用策略具备视频源", not missing_source, "缺少视频源：" + "、".join(missing_source[:5]) if missing_source else "视频源完整")
        add("运行守护有最近采样", bool(stability_samples), "已有运行采样" if stability_samples else "建议启用前先记录运行守护采样", warn_only=True)
    elif template_key == "backup_restore":
        add("存在可恢复备份", bool(backups), backups[0].backup_dir if backups else "未找到站点备份")
        if backups:
            verification = verify_site_backup_package(backups[0].backup_dir, project_root=root)
            add("备份完整性校验", bool(verification.get("ok")), "；".join(verification.get("issues") or []) or "校验通过")
    else:
        add("统一模型目录可用", bool(latest_model), latest_model or "未找到统一模型目录中的 .pt 模型")
        add("站点备份已生成", bool(backups), backups[0].backup_dir if backups else "交付前建议先创建站点级备份", warn_only=True)
        add("稳定性采样已留档", bool(stability_samples), "已有运行守护采样" if stability_samples else "建议交付前至少记录一次采样", warn_only=True)
        add(
            "验收报告可追溯",
            bool(list_field_acceptance_reports(project_root=root)),
            "验收报告中心已有记录" if list_field_acceptance_reports(project_root=root) else "尚未生成验收报告",
            warn_only=True,
        )

    return template_name, items


def list_field_inspection_tasks(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[FieldInspectionTaskRecord]:
    """读取现场巡检任务模板执行记录。"""

    records = _list_records_from_index(
        _field_inspection_task_path(project_root),
        "tasks",
        FieldInspectionTaskRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def run_field_inspection_template(
    template_key: str,
    *,
    project_root: str | Path | None = None,
) -> FieldInspectionTaskRecord:
    """执行预置现场巡检清单，并生成中文留档报告。"""

    root = _get_project_root(project_root)
    key = str(template_key or "delivery").strip().lower()
    if key not in {"delivery", "model_switch", "camera_enable", "backup_restore"}:
        key = "delivery"
    created_at = _now_text()
    task_id = f"field_inspection_{key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    template_name, items = _build_field_template_items(key, root)
    passed = sum(1 for item in items if item.get("status") == "通过")
    failed = sum(1 for item in items if item.get("status") == "未通过")
    warnings = sum(1 for item in items if item.get("status") == "提醒")
    suggestions = [f"{item['name']}：{item['detail']}" for item in items if item.get("status") in {"提醒", "未通过"}]
    status = "需处理" if failed else ("有提醒" if warnings else "已通过")
    report_dir = _ops_center_dir(root) / "field_inspection_tasks"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{task_id}.md"
    lines = [
        f"# {template_name}",
        "",
        f"- 执行时间：{created_at}",
        f"- 总体状态：{status}",
        f"- 通过：{passed}",
        f"- 未通过：{failed}",
        f"- 提醒：{warnings}",
        "",
        "## 检查项",
    ]
    lines.extend(f"- [{item.get('status')}] {item.get('name')}：{item.get('detail')}" for item in items)
    lines.extend(["", "## 中文修复建议"])
    lines.extend(f"- {item}" for item in suggestions)
    if not suggestions:
        lines.append("- 暂无需要处理的问题，可继续执行现场操作。")
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = FieldInspectionTaskRecord(
        task_id=task_id,
        template_key=key,
        template_name=template_name,
        created_at=created_at,
        status=status,
        passed=passed,
        failed=failed,
        warnings=warnings,
        report_path=str(report_path),
        items=items,
        suggestions=suggestions,
    )
    rows = _read_list_payload(_field_inspection_task_path(root), "tasks")
    rows.insert(0, asdict(record))
    _write_list_payload(_field_inspection_task_path(root), "tasks", rows[:300])
    return record


_LOG_ANOMALY_RULES = {
    "摄像头": ("rtsp", "camera", "videocapture", "frame", "stream", "摄像头", "断流", "掉帧"),
    "模型": ("model", "weights", ".pt", ".onnx", "yolo", "模型", "权重", "推理"),
    "配置": ("config", "yaml", "json", "path", "配置", "路径"),
    "资源": ("cuda", "out of memory", "memory", "disk", "cpu", "gpu", "显存", "内存", "磁盘"),
    "权限": ("permission", "denied", "access", "权限", "拒绝访问", "无权限"),
}


def _discover_log_paths(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for base in (root / "runs", root / "logs"):
        if not base.is_dir():
            continue
        for pattern in ("*.log", "*.txt"):
            candidates.extend(path for path in base.rglob(pattern) if path.is_file())
    candidates.extend(path for path in root.glob("*.log") if path.is_file())
    unique = {str(path.resolve()): path for path in candidates}
    return sorted(unique.values(), key=lambda item: item.stat().st_mtime, reverse=True)[:40]


def list_log_anomaly_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[LogAnomalyReport]:
    """读取日志异常智能归类报告记录。"""

    records = _list_records_from_index(
        _log_anomaly_report_index_path(project_root),
        "reports",
        LogAnomalyReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def link_runtime_guard_alerts(
    *,
    project_root: str | Path | None = None,
    samples: list[StabilitySampleRecord] | None = None,
    memory_growth_mb: float | None = None,
    max_threads: int | None = None,
    min_fps: float | None = None,
    config: Any = None,
    now: datetime | None = None,
    notification_sender=None,
    notification_hub=None,
) -> list[RuntimeGuardAlertEvent]:
    """把运行守护风险自动推送到消息中心，并生成处置工单。"""

    root = _get_project_root(project_root)
    policy = RuntimeGuardAlertPolicy.from_config(config)
    if memory_growth_mb is not None:
        policy = RuntimeGuardAlertPolicy(**{**asdict(policy), "memory_growth_mb": max(float(memory_growth_mb), 0.0)})
    if max_threads is not None:
        policy = RuntimeGuardAlertPolicy(**{**asdict(policy), "max_threads": max(int(max_threads), 1)})
    if min_fps is not None:
        policy = RuntimeGuardAlertPolicy(**{**asdict(policy), "min_fps": max(float(min_fps), 0.0)})
    sample_rows = (
        list(samples) if samples is not None else list_stability_samples(project_root=root, limit=policy.sample_window)
    )
    if not sample_rows:
        return []

    ordered = sorted(sample_rows, key=lambda item: _sort_time_key(getattr(item, "sampled_at", "")))
    latest = ordered[-1]
    latest_at = str(getattr(latest, "sampled_at", "") or _now_text())
    now_dt = now or datetime.now()
    now_text = _now_text(now_dt)
    issues = evaluate_runtime_guard_trends(ordered, policy)

    if not issues:
        return []

    if callable(notification_sender):
        initial_channels = ("custom",)
        initial_error = ""
    else:
        if notification_hub is None:
            from yolov8.core.notification_hub import NotificationHub

            notification_hub = NotificationHub.instance(config)
        readiness = notification_hub.channel_readiness()
        enabled_channels = tuple(name for name, value in readiness.items() if value is not None)
        initial_channels = enabled_channels if any(readiness.get(name) is True for name in enabled_channels) else ()
        initial_error = "" if initial_channels else "没有配置完整的可用通知通道"

    path = _runtime_guard_event_path(root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
    existing_ids = {str(row.get("event_id", "")) for row in rows if isinstance(row, dict)}
    created: list[RuntimeGuardAlertEvent] = []
    for issue in issues:
        in_cooldown = False
        if policy.cooldown_minutes > 0.0:
            for row in rows:
                if not isinstance(row, dict) or str(row.get("category", "")) != issue.category:
                    continue
                if str(row.get("status", "待确认") or "待确认") == "已恢复":
                    continue
                created_at = _parse_time(row.get("created_at"))
                if created_at is not None and (now_dt - created_at).total_seconds() < policy.cooldown_minutes * 60.0:
                    in_cooldown = True
                    break
        if in_cooldown:
            continue
        event_id = (
            "guard_"
            + _sha1_text(
                "|".join(
                    [
                        issue.category,
                        latest_at,
                        f"{issue.metric_value:.2f}",
                    ]
                )
            )[:12]
        )
        if event_id in existing_ids:
            continue
        event = RuntimeGuardAlertEvent(
            event_id=event_id,
            created_at=now_text,
            category=issue.category,
            severity=issue.severity,
            summary=issue.summary,
            details=issue.details,
            suggestions=list(issue.suggestions),
            sample_at=latest_at,
            metric_value=round(issue.metric_value, 2),
        )
        ticket = create_alert_ticket(
            {
                "id": event.event_id,
                "rule_name": "运行守护告警联动",
                "matched_classes": event.category,
                "matched_count": 2 if event.severity == "高" else 1,
                "clip_path": event.details,
            },
            project_root=root,
            note=f"{event.summary}。{'；'.join(event.suggestions)}",
        )
        event.ticket_id = ticket.ticket_id
        event.notification_pending = bool(initial_channels)
        event.notification_pending_channels = list(initial_channels)
        event.notification_attempt_count = 1 if initial_channels else 0
        event.last_notification_attempt_at = now_text if initial_channels else ""
        event.notification_channel_attempts = {channel: 1 for channel in initial_channels}
        event.notification_error = initial_error
        created.append(event)
        existing_ids.add(event_id)

    if created:
        with _RUNTIME_GUARD_EVENT_LOCK:
            latest_rows = _read_list_payload(path, "events")
            latest_ids = {str(row.get("event_id", "")) for row in latest_rows if isinstance(row, dict)}
            persisted = [item for item in created if item.event_id not in latest_ids]
            _write_list_payload(
                path,
                "events",
                [asdict(item) for item in persisted] + latest_rows[: 500 - len(persisted)],
            )
            created = persisted

    delivered: list[RuntimeGuardAlertEvent] = []
    for event in created:
        if not initial_channels:
            delivered.append(event)
            continue

        def _complete(
            results,
            event_id=event.event_id,
            attempt_number=event.notification_attempt_count,
            project_root=root,
            notification_config=config,
        ):
            record_runtime_guard_notification_delivery_result(
                event_id,
                results,
                project_root=project_root,
                attempt_number=attempt_number,
                config=notification_config,
            )

        accepted, error = _send_runtime_guard_notification(
            event,
            notification_sender,
            config=config,
            channels=initial_channels,
            on_complete=_complete,
            notification_hub=notification_hub,
        )
        if accepted:
            _mark_runtime_guard_notification_dispatched(
                event.event_id,
                project_root=root,
            )
        else:
            record_runtime_guard_notification_delivery_result(
                event.event_id,
                {channel: False for channel in initial_channels},
                project_root=root,
                dispatch_accepted=False,
                error=error,
                attempt_number=event.notification_attempt_count,
                config=config,
            )
        delivered.append(_get_runtime_guard_alert_event(event.event_id, project_root=root))
    return delivered


def update_runtime_guard_alert_event(
    event_id: str,
    *,
    action: str,
    project_root: str | Path | None = None,
    operator: str = "",
    note: str = "",
    now: datetime | None = None,
) -> RuntimeGuardAlertEvent:
    """Acknowledge or recover an alert event and synchronize its linked ticket."""
    normalized_action = str(action or "").strip().lower()
    if normalized_action in {"ack", "acknowledge", "确认", "处理中"}:
        target_status = "处理中"
    elif normalized_action in {"recover", "resolve", "恢复", "已恢复"}:
        target_status = "已恢复"
    else:
        raise ValueError(f"不支持的运行守护告警操作: {action}")

    root = _get_project_root(project_root)
    path = _runtime_guard_event_path(root)
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(path, "events")
    operator_text = str(operator or resolve_ops_operator()).strip() or "系统操作员"
    action_at = _now_text(now or datetime.now())
    note_text = str(note or "").strip()

    for row in rows:
        if not isinstance(row, dict) or str(row.get("event_id", "")) != str(event_id):
            continue
        current_status = str(row.get("status", "待确认") or "待确认")
        if current_status == "已恢复" and target_status == "处理中":
            raise ValueError("已恢复告警不能重新确认，请等待新的异常事件")

        ticket_id = str(row.get("ticket_id", "") or "")
        if ticket_id:
            ticket_map = {ticket.ticket_id: ticket for ticket in list_alert_tickets(project_root=root)}
            ticket = ticket_map.get(ticket_id)
            existing_note = str(getattr(ticket, "note", "") or "")
            action_label = "确认" if target_status == "处理中" else "恢复"
            audit_note = f"运行守护告警已由 {operator_text}{action_label}"
            if note_text:
                audit_note += f"：{note_text}"
            merged_note = "；".join(item for item in (existing_note, audit_note) if item)
            update_alert_ticket(
                ticket_id,
                status="处理中" if target_status == "处理中" else "已处置",
                project_root=root,
                assignee=operator_text,
                note=merged_note,
            )

        with _RUNTIME_GUARD_EVENT_LOCK:
            latest_rows = _read_list_payload(path, "events")
            for latest_index, latest_row in enumerate(latest_rows):
                if not isinstance(latest_row, dict) or str(latest_row.get("event_id", "")) != str(event_id):
                    continue
                latest_row["status"] = target_status
                if target_status == "处理中":
                    latest_row["acknowledged_at"] = action_at
                    latest_row["acknowledged_by"] = operator_text
                else:
                    if not str(latest_row.get("acknowledged_at", "") or ""):
                        latest_row["acknowledged_at"] = action_at
                        latest_row["acknowledged_by"] = operator_text
                    latest_row["recovered_at"] = action_at
                    latest_row["recovered_by"] = operator_text
                if note_text:
                    latest_row["resolution_note"] = note_text
                latest_rows[latest_index] = latest_row
                _write_list_payload(path, "events", latest_rows)
                return RuntimeGuardAlertEvent(**latest_row)
    raise ValueError(f"未找到运行守护告警事件: {event_id}")


def bulk_update_runtime_guard_alert_events(
    event_ids: list[str],
    *,
    action: str,
    project_root: str | Path | None = None,
    operator: str = "",
    note: str = "",
    now: datetime | None = None,
) -> list[RuntimeGuardAlertEvent]:
    """Apply one acknowledgement/recovery action to a validated event batch."""
    normalized_ids = list(dict.fromkeys(str(item or "").strip() for item in event_ids))
    normalized_ids = [item for item in normalized_ids if item]
    if not normalized_ids:
        raise ValueError("请至少选择一条运行守护告警")
    with _RUNTIME_GUARD_EVENT_LOCK:
        rows = _read_list_payload(_runtime_guard_event_path(project_root), "events")
    existing = {
        str(row.get("event_id", "")): str(row.get("status", "待确认") or "待确认") for row in rows if isinstance(row, dict)
    }
    missing = [event_id for event_id in normalized_ids if event_id not in existing]
    if missing:
        raise ValueError(f"未找到运行守护告警事件: {', '.join(missing)}")
    if str(action or "").strip().lower() in {"ack", "acknowledge", "确认", "处理中"}:
        recovered = [event_id for event_id in normalized_ids if existing[event_id] == "已恢复"]
        if recovered:
            raise ValueError("已恢复告警不能重新确认")
    return [
        update_runtime_guard_alert_event(
            event_id,
            action=action,
            project_root=project_root,
            operator=operator,
            note=note,
            now=now,
        )
        for event_id in normalized_ids
    ]


def retry_runtime_guard_alert_notification(
    event_id: str,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    notification_sender=None,
    notification_hub=None,
    now: datetime | None = None,
) -> RuntimeGuardAlertEvent:
    """Retry one failed notification with configured attempt and cooldown guards."""
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    now_dt = now or datetime.now()
    event = _get_runtime_guard_alert_event(event_id, project_root=project_root)
    if event.notification_sent:
        return event
    if event.notification_pending:
        raise ValueError("通知仍在发送中，请等待通道返回结果")
    last_attempt = _parse_time(event.last_notification_attempt_at)
    if last_attempt is not None:
        elapsed = (now_dt - last_attempt).total_seconds()
        if elapsed < policy.cooldown_sec:
            remaining = max(policy.cooldown_sec - elapsed, 0.0)
            raise ValueError(f"通知重试冷却中，请等待 {remaining:.0f} 秒")

    if callable(notification_sender):
        failed_sender_channels = {
            str(name): True for name, value in dict(event.notification_channel_results or {}).items() if value is False
        }
        readiness = failed_sender_channels or {"custom": True}
    else:
        if notification_hub is None:
            from yolov8.core.notification_hub import NotificationHub

            notification_hub = NotificationHub.instance(config)
        readiness = notification_hub.channel_readiness()
    channels = select_runtime_guard_retry_channels(event, policy, readiness)
    if not channels:
        failed_channels = list(event.notification_failed_channels or [])
        channel_attempts = dict(event.notification_channel_attempts or {})
        if failed_channels and all(
            int(channel_attempts.get(name, event.notification_attempt_count) or 0) >= policy.max_attempts
            for name in failed_channels
        ):
            raise ValueError("通知失败通道的重试次数已达到上限")
        raise ValueError("通知失败通道当前未配置完整或尚未就绪")

    event = _prepare_runtime_guard_notification_attempt(
        event_id,
        channels,
        project_root=project_root,
        attempted_at=now_dt,
    )

    attempt_number = event.notification_attempt_count

    def _complete(results):
        record_runtime_guard_notification_delivery_result(
            event_id,
            results,
            project_root=project_root,
            attempt_number=attempt_number,
            config=config,
        )

    accepted, error = _send_runtime_guard_notification(
        event,
        notification_sender,
        config=config,
        force=True,
        channels=channels,
        on_complete=_complete,
        notification_hub=notification_hub,
    )
    if accepted:
        _mark_runtime_guard_notification_dispatched(
            event_id,
            project_root=project_root,
        )
    else:
        record_runtime_guard_notification_delivery_result(
            event_id,
            {channel: False for channel in channels},
            project_root=project_root,
            dispatch_accepted=False,
            error=error,
            attempt_number=attempt_number,
            config=config,
        )
    return _get_runtime_guard_alert_event(event_id, project_root=project_root)


def summarize_runtime_guard_alerts(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Summarize alert lifecycle and notification delivery indicators."""
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    events = list_runtime_guard_alert_events(project_root=project_root)
    summary = build_runtime_guard_alert_summary(events, policy, now=now)
    deliveries = list_runtime_guard_notification_deliveries(
        project_root=project_root,
        limit=policy.delivery_history_limit,
        config=config,
    )
    summary.update(
        build_runtime_guard_delivery_summary(
            deliveries,
            sla_ms=policy.delivery_sla_ms,
        )
    )
    return summary


def _recover_stale_runtime_guard_notification_attempts(
    *,
    project_root: str | Path | None,
    config: Any,
    policy: RuntimeGuardNotificationRetryPolicy,
    now: datetime | None,
) -> int:
    """Finalize dispatches whose completion callback was lost after a crash."""
    now_dt = now or datetime.now()
    recovered_count = 0
    events = list_runtime_guard_alert_events(project_root=project_root)
    for event in events:
        if not event.notification_pending:
            continue
        attempted_at = (
            _parse_time(event.last_notification_attempt_at)
            or _parse_time(event.created_at)
        )
        if attempted_at is None:
            continue
        elapsed_sec = (now_dt - attempted_at).total_seconds()
        if elapsed_sec < policy.pending_timeout_sec:
            continue
        channels = tuple(
            str(name or "").strip().lower()
            for name in event.notification_pending_channels
            if str(name or "").strip()
        )
        if not channels:
            channels = tuple(
                str(name or "").strip().lower()
                for name in event.notification_failed_channels
                if str(name or "").strip()
            )
        if not channels:
            channels = tuple(
                str(name or "").strip().lower()
                for name in dict(event.notification_channel_attempts or {})
                if str(name or "").strip()
            ) or ("custom",)
        record_runtime_guard_notification_delivery_result(
            event.event_id,
            {channel: False for channel in channels},
            project_root=project_root,
            completed_at=now_dt,
            dispatch_accepted=event.notification_dispatch_accepted,
            error=(
                f"通知投递超过 {policy.pending_timeout_sec:g} 秒未返回，"
                "已回收并进入重试流程"
            ),
            attempt_number=event.notification_attempt_count,
            config=config,
        )
        recovered_count += 1
    return recovered_count


def retry_pending_runtime_guard_notifications(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    notification_sender=None,
    notification_hub=None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Retry a bounded batch of eligible active notification failures."""
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    base_result: dict[str, Any] = {
        "enabled": policy.auto_retry_enabled,
        "candidate_count": 0,
        "attempted_count": 0,
        "succeeded_count": 0,
        "pending_count": 0,
        "failed_count": 0,
        "skipped_not_ready_count": 0,
        "failures": [],
        "blocked_reason": "",
        "stale_pending_recovered_count": 0,
    }
    base_result["stale_pending_recovered_count"] = (
        _recover_stale_runtime_guard_notification_attempts(
            project_root=project_root,
            config=config,
            policy=policy,
            now=now,
        )
    )
    if not policy.auto_retry_enabled:
        base_result["blocked_reason"] = "自动重试已禁用"
        return base_result
    events = list_runtime_guard_alert_events(project_root=project_root)
    if callable(notification_sender):
        readiness = {"custom": True}
        for event in events:
            for name, value in dict(event.notification_channel_results or {}).items():
                if value is False:
                    readiness[str(name)] = True
    else:
        if notification_hub is None:
            from yolov8.core.notification_hub import NotificationHub

            notification_hub = NotificationHub.instance(config)
        readiness = notification_hub.channel_readiness()
        if not any(value is True for value in readiness.values()):
            base_result["blocked_reason"] = "没有配置完整的可用通知通道"
            return base_result

    all_candidates = select_runtime_guard_notification_retry_candidates(
        events,
        policy,
        now=now,
    )
    candidates = select_runtime_guard_notification_retry_candidates(
        events,
        policy,
        now=now,
        readiness=readiness,
    )
    base_result["skipped_not_ready_count"] = max(
        len(all_candidates) - len(candidates),
        0,
    )
    base_result["candidate_count"] = len(candidates)
    for event in candidates:
        event_id = str(getattr(event, "event_id", "") or "")
        try:
            updated = retry_runtime_guard_alert_notification(
                event_id,
                project_root=project_root,
                config=config,
                notification_sender=notification_sender,
                notification_hub=notification_hub,
                now=now,
            )
            base_result["attempted_count"] += 1
            if updated.notification_pending:
                base_result["pending_count"] += 1
            elif updated.notification_sent:
                base_result["succeeded_count"] += 1
            else:
                base_result["failed_count"] += 1
                base_result["failures"].append(f"{event_id}: {updated.notification_error or '通知仍未发送'}")
        except Exception as exc:
            base_result["attempted_count"] += 1
            base_result["failed_count"] += 1
            base_result["failures"].append(f"{event_id}: {exc}")
    base_result["summary"] = summarize_runtime_guard_alerts(
        project_root=project_root,
        config=config,
        now=now,
    )
    return base_result


def probe_runtime_guard_notification_channels(
    *,
    config: Any = None,
    notification_hub=None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Send one explicit test notification and normalize channel health."""
    try:
        if notification_hub is None:
            from yolov8.core.notification_hub import NotificationHub

            notification_hub = NotificationHub.instance(config)
        results = notification_hub.test_send()
        if not isinstance(results, dict):
            raise TypeError("通知通道检测结果格式无效")
        normalized_results = dict(results)
        error = str(normalized_results.pop("error", "") or "")
        return build_runtime_guard_notification_health(
            normalized_results,
            checked_at=now,
            error=error,
        )
    except Exception as exc:
        return build_runtime_guard_notification_health(
            {},
            checked_at=now,
            error=str(exc),
        )


def export_runtime_guard_alert_audit(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    limit: int | None = None,
    config: Any = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Export alert lifecycle, ticket, and notification state as UTF-8 CSV."""
    root = _get_project_root(project_root)
    events = list_runtime_guard_alert_events(
        project_root=root,
        status=status,
        limit=limit,
    )
    generated_at = now or datetime.now()
    export_dir = _ops_center_dir(root) / "runtime_guard_audits"
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"runtime_guard_audit_{generated_at.strftime('%Y%m%d_%H%M%S_%f')}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "事件编号",
                "触发时间",
                "采样时间",
                "类别",
                "级别",
                "状态",
                "指标值",
                "工单编号",
                "确认时间",
                "确认人",
                "恢复时间",
                "恢复人",
                "处置备注",
                "通知状态",
                "后台受理",
                "发送中",
                "通知尝试次数",
                "最后通知时间",
                "逐通道结果",
                "逐通道次数",
                "本次投递通道",
                "失败通道",
                "送达时间",
                "通知错误",
                "摘要",
                "详情",
                "死信",
                "死信时间",
                "死信周期",
                "升级工单",
                "升级级别",
                "升级负责人",
                "重投次数",
                "最后重投时间",
                "最后重投人",
            ]
        )
        for event in events:
            if event.notification_pending:
                notification_status = "发送中"
            elif event.notification_sent:
                notification_status = "全部送达"
            elif any(value is True for value in event.notification_channel_results.values()):
                notification_status = "部分失败"
            elif event.notification_channel_results:
                notification_status = "发送失败"
            else:
                notification_status = "未配置"
            writer.writerow(
                [
                    event.event_id,
                    event.created_at,
                    event.sample_at,
                    event.category,
                    event.severity,
                    event.status,
                    event.metric_value,
                    event.ticket_id,
                    event.acknowledged_at,
                    event.acknowledged_by,
                    event.recovered_at,
                    event.recovered_by,
                    event.resolution_note,
                    notification_status,
                    "是" if event.notification_dispatch_accepted else "否",
                    "是" if event.notification_pending else "否",
                    event.notification_attempt_count,
                    event.last_notification_attempt_at,
                    json.dumps(event.notification_channel_results, ensure_ascii=False),
                    json.dumps(event.notification_channel_attempts, ensure_ascii=False),
                    ",".join(event.notification_pending_channels),
                    ",".join(event.notification_failed_channels),
                    event.notification_delivered_at,
                    event.notification_error,
                    event.summary,
                    event.details,
                    "是" if event.notification_dead_letter else "否",
                    event.notification_dead_letter_at,
                    event.notification_dead_letter_cycle,
                    event.notification_escalation_ticket_id,
                    event.notification_escalation_level,
                    event.notification_escalation_assignee,
                    event.notification_requeue_count,
                    event.notification_last_requeued_at,
                    event.notification_last_requeued_by,
                ]
            )
    policy = RuntimeGuardNotificationRetryPolicy.from_config(config)
    summary = build_runtime_guard_alert_summary(events, policy, now=generated_at)
    event_ids = {event.event_id for event in events}
    deliveries = [
        record
        for record in list_runtime_guard_notification_deliveries(
            project_root=root,
            limit=policy.delivery_history_limit,
            config=config,
        )
        if record.event_id in event_ids
    ]
    delivery_path = export_dir / (f"runtime_guard_delivery_audit_{generated_at.strftime('%Y%m%d_%H%M%S_%f')}.csv")
    with delivery_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "投递编号",
                "事件编号",
                "尝试序号",
                "开始时间",
                "完成时间",
                "耗时(ms)",
                "投递状态",
                "通道",
                "逐通道结果",
                "逐通道耗时(ms)",
                "失败通道",
                "SLA(ms)",
                "SLA超时",
                "错误",
                "死信",
                "升级工单",
                "升级级别",
                "升级负责人",
            ]
        )
        for delivery in deliveries:
            writer.writerow(
                [
                    delivery.delivery_id,
                    delivery.event_id,
                    delivery.attempt_number,
                    delivery.attempted_at,
                    delivery.completed_at,
                    delivery.latency_ms,
                    delivery.status,
                    ",".join(delivery.channels),
                    json.dumps(delivery.channel_results, ensure_ascii=False),
                    json.dumps(delivery.channel_latency_ms, ensure_ascii=False),
                    ",".join(delivery.failed_channels),
                    delivery.sla_ms,
                    "是" if delivery.sla_breached else "否",
                    delivery.error,
                    "是" if delivery.dead_letter else "否",
                    delivery.escalation_ticket_id,
                    delivery.escalation_level,
                    delivery.escalation_assignee,
                ]
            )
    summary.update(
        build_runtime_guard_delivery_summary(
            deliveries,
            sla_ms=policy.delivery_sla_ms,
        )
    )
    return {
        "csv_path": str(path),
        "event_count": len(events),
        "delivery_csv_path": str(delivery_path),
        "delivery_count": len(deliveries),
        "status": status or "全部",
        "summary": summary,
    }


def classify_log_anomalies(
    log_paths: list[str | Path] | None = None,
    *,
    project_root: str | Path | None = None,
    max_lines: int = 2000,
) -> LogAnomalyReport:
    """按摄像头、模型、配置、资源、权限对 GUI/训练/推理日志做中文归类。"""

    root = _get_project_root(project_root)
    paths = [Path(item) for item in log_paths] if log_paths else _discover_log_paths(root)
    report_id = f"log_anomaly_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    generated_at = _now_text()
    categories: dict[str, dict[str, Any]] = {
        name: {"count": 0, "examples": []} for name in (*_LOG_ANOMALY_RULES.keys(), "其他异常")
    }
    total_lines = 0
    source_count = 0
    for raw_path in paths:
        path = raw_path if raw_path.is_absolute() else root / raw_path
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError as exc:
            bucket = categories["其他异常"]
            bucket["count"] += 1
            if len(bucket["examples"]) < 5:
                bucket["examples"].append(f"{path.name}: log read failed: {exc}")
            continue
        source_count += 1
        for line in lines[-max_lines:]:
            total_lines += 1
            lowered = line.lower()
            matched = False
            for category, patterns in _LOG_ANOMALY_RULES.items():
                if any(pattern in lowered for pattern in patterns):
                    bucket = categories[category]
                    bucket["count"] += 1
                    if len(bucket["examples"]) < 5:
                        bucket["examples"].append(f"{path.name}: {line[:180]}")
                    matched = True
            if not matched and any(
                token in lowered
                for token in ("error", "exception", "traceback", "failed", "warning", "错误", "异常", "失败", "告警")
            ):
                bucket = categories["其他异常"]
                bucket["count"] += 1
                if len(bucket["examples"]) < 5:
                    bucket["examples"].append(f"{path.name}: {line[:180]}")

    suggestions: list[str] = []
    if categories["摄像头"]["count"]:
        suggestions.append("摄像头类异常较多时，请优先检查 RTSP 地址、网络抖动、帧率和摄像头供电。")
    if categories["模型"]["count"]:
        suggestions.append("模型类异常建议核对统一模型目录、默认模型路径、权重格式和 CUDA/ONNX 兼容性。")
    if categories["配置"]["count"]:
        suggestions.append("配置类异常建议检查 config.yaml、数据集 YAML、路径分隔符和文件是否存在。")
    if categories["资源"]["count"]:
        suggestions.append("资源类异常建议查看显存、内存、磁盘剩余空间，并将训练/验证任务进入资源排队中心。")
    if categories["权限"]["count"]:
        suggestions.append("权限类异常建议以管理员权限运行，或检查模型、日志、备份目录的读写权限。")
    if not suggestions:
        suggestions.append("未发现明显异常分类，建议保留日志并继续采样。")

    report_dir = _ops_center_dir(root) / "log_anomaly_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 日志异常智能归类报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 日志来源数：{source_count}",
        f"- 扫描行数：{total_lines}",
        "",
        "## 分类统计",
    ]
    for name, bucket in categories.items():
        lines.append(f"- {name}：{bucket['count']} 条")
    lines.extend(["", "## 典型样例"])
    for name, bucket in categories.items():
        if not bucket["examples"]:
            continue
        lines.append(f"### {name}")
        lines.extend(f"- {item}" for item in bucket["examples"])
    lines.extend(["", "## 中文修复建议"])
    lines.extend(f"- {item}" for item in suggestions)
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = LogAnomalyReport(
        report_id=report_id,
        generated_at=generated_at,
        source_count=source_count,
        total_lines=total_lines,
        categories=categories,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_log_anomaly_report_index_path(root), "reports")
    rows.insert(0, asdict(record))
    _write_list_payload(_log_anomaly_report_index_path(root), "reports", rows[:200])
    return record
