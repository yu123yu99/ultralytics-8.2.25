"""Remote assistance, SLA, and duty-report helpers for ops closed-loop flows."""

from __future__ import annotations

from yolov8.apps.notification_delivery import (
    NotificationDeliveryPolicy,
    apply_notification_delivery_state,
    dispatch_notification,
    recover_stale_notification_delivery,
)
from yolov8.utils.ops_feature_hub_compat import (
    AlertTicketRecord,
    Any,
    Path,
    ProductionDutyDailyReport,
    RemoteAdviceSLAEventRecord,
    RemoteAssistanceAdviceRecord,
    _get_project_root,
    _list_records_from_index,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _production_duty_report_path,
    _read_json,
    _read_list_payload,
    _remote_assistance_path,
    _remote_assistance_sla_path,
    _sha1_text,
    _write_json,
    _write_list_payload,
    asdict,
    create_alert_ticket,
    datetime,
    list_alert_tickets,
    list_camera_inference_policies,
    list_dataset_governance_tasks,
    list_model_release_records,
    list_runtime_guard_alert_events,
    list_stability_inspections,
    shutil,
    timedelta,
    update_alert_ticket,
    zipfile,
)
from yolov8.utils.ops_notification_store import JsonListRecordStore

__all__ = [
    "import_remote_assistance_advice",
    "list_remote_assistance_advices",
    "map_remote_advice_to_ticket_template",
    "create_tickets_from_remote_advice",
    "list_remote_advice_sla_events",
    "run_remote_advice_sla_followups",
    "list_production_duty_daily_reports",
    "generate_production_duty_daily_report",
]

_COMPAT_NAMES = (
    "AlertTicketRecord",
    "Any",
    "Path",
    "ProductionDutyDailyReport",
    "RemoteAdviceSLAEventRecord",
    "RemoteAssistanceAdviceRecord",
    "_get_project_root",
    "_list_records_from_index",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_production_duty_report_path",
    "_read_json",
    "_read_list_payload",
    "_remote_assistance_path",
    "_remote_assistance_sla_path",
    "_sha1_text",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "create_alert_ticket",
    "datetime",
    "list_alert_tickets",
    "list_camera_inference_policies",
    "list_dataset_governance_tasks",
    "list_model_release_records",
    "list_runtime_guard_alert_events",
    "list_stability_inspections",
    "shutil",
    "timedelta",
    "update_alert_ticket",
    "zipfile",
)

def _extract_remote_advice_source(source: Path, extract_dir: Path) -> Path:
    if source.is_dir():
        return source
    if source.suffix.lower() != ".zip":
        return source.parent
    extract_dir.mkdir(parents=True, exist_ok=True)
    root = extract_dir.resolve()
    with zipfile.ZipFile(source, "r") as zf:
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()
            if not str(target).startswith(str(root)):
                continue
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    return extract_dir

def _collect_suggestions_from_payload(payload: Any) -> list[str]:
    suggestions: list[str] = []
    if isinstance(payload, str):
        text = payload.strip()
        if text:
            suggestions.append(text)
    elif isinstance(payload, list):
        for item in payload:
            suggestions.extend(_collect_suggestions_from_payload(item))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            key_text = str(key).lower()
            if key_text in {"suggestions", "fix_suggestions", "advice", "advice_items", "建议", "修复建议"}:
                suggestions.extend(_collect_suggestions_from_payload(value))
            elif isinstance(value, (dict, list)):
                suggestions.extend(_collect_suggestions_from_payload(value))
    return suggestions

def import_remote_assistance_advice(
    source_path: str | Path,
    *,
    project_root: str | Path | None = None,
    auto_map: bool = True,
    template_name: str = "远程诊断处置模板",
    assignee: str = "现场负责人",
    sla_hours: int = 24,
) -> RemoteAssistanceAdviceRecord:
    """导入远程协助返回的建议包，并生成中文建议台账。"""

    root = _get_project_root(project_root)
    source = Path(source_path)
    if not source.exists():
        raise FileNotFoundError(f"远程协助建议包不存在：{source}")
    imported_at = _now_text()
    advice_id = f"remote_advice_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_sha1_text(str(source))[:6]}"
    import_dir = _ops_center_dir(root) / "remote_assistance" / advice_id
    parsed_root = _extract_remote_advice_source(source, import_dir)

    suggestions: list[str] = []
    for json_file in sorted(parsed_root.rglob("*.json")) if parsed_root.is_dir() else []:
        payload = _read_json(json_file, {})
        suggestions.extend(_collect_suggestions_from_payload(payload))
    for text_file in sorted(parsed_root.rglob("*")) if parsed_root.is_dir() else []:
        if text_file.suffix.lower() not in {".md", ".txt"} or not text_file.is_file():
            continue
        for line in text_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip().lstrip("-*0123456789.、)） ").strip()
            if stripped and any(token in stripped for token in ("建议", "修复", "检查", "清理", "回滚", "补充", "配置")):
                suggestions.append(stripped)

    seen: set[str] = set()
    normalized: list[str] = []
    for item in suggestions:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            normalized.append(text)
    if not normalized:
        normalized.append("未解析到结构化建议，请人工查看导入包内的说明文件。")

    report_dir = _ops_center_dir(root) / "remote_assistance_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{advice_id}.md"
    lines = [
        "# 远程协助建议导入记录",
        "",
        f"- 导入时间：{imported_at}",
        f"- 来源：{source}",
        f"- 建议数量：{len(normalized)}",
        "",
        "## 建议项",
        *[f"- {item}" for item in normalized],
    ]
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = RemoteAssistanceAdviceRecord(
        advice_id=advice_id,
        imported_at=imported_at,
        source_path=str(source),
        suggestion_count=len(normalized),
        suggestions=normalized,
        extract_dir=str(import_dir if source.suffix.lower() == ".zip" else parsed_root),
        report_path=str(report_path),
    )
    rows = _read_list_payload(_remote_assistance_path(root), "advices")
    rows.insert(0, asdict(record))
    _write_list_payload(_remote_assistance_path(root), "advices", rows[:200])
    if auto_map:
        return map_remote_advice_to_ticket_template(
            project_root=root,
            advice_id=record.advice_id,
            template_name=template_name,
            assignee=assignee,
            sla_hours=sla_hours,
        )
    return record

def list_remote_assistance_advices(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[RemoteAssistanceAdviceRecord]:
    """读取远程协助建议导入记录。"""

    records = _list_records_from_index(_remote_assistance_path(project_root), "advices", RemoteAssistanceAdviceRecord)
    records = sorted(records, key=lambda item: item.imported_at, reverse=True)
    return records[:limit] if limit else records

def map_remote_advice_to_ticket_template(
    *,
    project_root: str | Path | None = None,
    advice_id: str | None = None,
    template_name: str = "远程诊断处置模板",
    assignee: str = "现场负责人",
    sla_hours: int = 24,
) -> RemoteAssistanceAdviceRecord:
    """把远程建议映射成工单模板、责任人和处理 SLA。"""

    root = _get_project_root(project_root)
    path = _remote_assistance_path(root)
    rows = _read_list_payload(path, "advices")
    target_index = -1
    payload: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if advice_id and str(row.get("advice_id", "")) != advice_id:
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise ValueError("未找到可映射的远程协助建议。")

    record = RemoteAssistanceAdviceRecord(**payload)
    imported_dt = _parse_time(record.imported_at) or datetime.now()
    resolved_sla = max(int(sla_hours or 24), 1)
    due_at = imported_dt + timedelta(hours=resolved_sla)
    severe_count = sum(
        1 for item in record.suggestions if any(token in str(item) for token in ("回滚", "失败", "异常", "告警", "风险", "立即"))
    )
    summary = (
        f"{template_name}：共 {record.suggestion_count} 条建议，"
        f"高优先级 {severe_count} 条，责任人 {assignee}，SLA {resolved_sla} 小时。"
    )
    report_dir = _ops_center_dir(root) / "remote_assistance_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = report_dir / f"{record.advice_id}_mapping.md"
    lines = [
        "# 远程协助工单映射说明",
        "",
        f"- 建议编号：{record.advice_id}",
        f"- 模板名称：{template_name}",
        f"- 责任人：{assignee}",
        f"- SLA：{resolved_sla} 小时",
        f"- 截止时间：{_now_text(due_at)}",
        "",
        "## 工单摘要",
        f"- {summary}",
        "",
        "## 建议清单",
        *[f"- {item}" for item in record.suggestions],
    ]
    mapping_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    record.ticket_template_name = template_name
    record.suggested_assignee = assignee
    record.sla_hours = resolved_sla
    record.sla_due_at = _now_text(due_at)
    record.work_order_summary = summary
    record.report_path = str(mapping_path)
    if record.status == "已导入":
        record.status = "已映射工单模板"
    rows[target_index] = asdict(record)
    _write_list_payload(path, "advices", rows[:200])
    return record

def create_tickets_from_remote_advice(
    *,
    project_root: str | Path | None = None,
    advice_id: str | None = None,
    assignee: str = "现场负责人",
    max_items: int | None = None,
) -> list[AlertTicketRecord]:
    """把远程协助建议一键转成告警处置工单。"""

    root = _get_project_root(project_root)
    advices = list_remote_assistance_advices(project_root=root)
    advice = next((item for item in advices if item.advice_id == advice_id), None) if advice_id else (advices[0] if advices else None)
    if advice is None:
        return []

    suggestions = advice.suggestions[: max_items or len(advice.suggestions)]
    tickets: list[AlertTicketRecord] = []
    for index, suggestion in enumerate(suggestions, start=1):
        text = str(suggestion or "").strip()
        if not text:
            continue
        event_key = _sha1_text(f"{advice.advice_id}|{index}|{text}")[:12]
        severity_count = 2 if any(token in text for token in ("回滚", "立即", "失败", "风险", "异常", "告警")) else 1
        ticket = create_alert_ticket(
            {
                "id": f"{event_key}:remote_advice:{advice.advice_id}",
                "rule_name": f"远程协助建议 {index}",
                "camera_id": "远程协助",
                "matched_classes": "远程协助建议",
                "matched_count": severity_count,
                "actions_executed": text,
                "source_type": "remote_advice",
                "source_ref_id": advice.advice_id,
                "template_name": advice.ticket_template_name or "远程诊断处置模板",
                "sla_due_at": advice.sla_due_at,
                "sla_status": "待跟进",
            },
            project_root=root,
            assignee=advice.suggested_assignee or assignee,
            note=(
                f"来自远程协助建议包 {advice.advice_id}：{text}\n"
                f"工单模板：{advice.ticket_template_name or '远程诊断处置模板'}\n"
                f"责任人：{advice.suggested_assignee or assignee}\n"
                f"SLA：{int(advice.sla_hours or 24)} 小时，截止 {advice.sla_due_at or '待设定'}"
            ),
        )
        tickets.append(ticket)

    path = _remote_assistance_path(root)
    rows = _read_list_payload(path, "advices")
    ticket_ids = [ticket.ticket_id for ticket in tickets]
    for row in rows:
        if not isinstance(row, dict) or str(row.get("advice_id", "")) != advice.advice_id:
            continue
        existing = [str(item) for item in row.get("ticket_ids", []) if item]
        row["ticket_ids"] = list(dict.fromkeys(existing + ticket_ids))
        row["last_sla_status"] = "待跟进" if ticket_ids else row.get("last_sla_status", "")
        row["last_sla_check_at"] = _now_text()
        row["status"] = "已转工单" if ticket_ids else row.get("status", "已映射工单模板")
        break
    _write_list_payload(path, "advices", rows)
    return tickets

def list_remote_advice_sla_events(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[RemoteAdviceSLAEventRecord]:
    """读取远程建议工单的 SLA 联动记录。"""

    records = _list_records_from_index(_remote_assistance_sla_path(project_root), "events", RemoteAdviceSLAEventRecord)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def _send_sla_followup_notification(
    event: RemoteAdviceSLAEventRecord,
    sender=None,
    *,
    notification_hub=None,
    on_state_change=None,
    force: bool = False,
) -> bool:
    message = (
        f"远程建议 SLA 联动：{event.event_type}\n"
        f"工单：{event.ticket_id}\n"
        f"责任人：{event.assignee or '现场负责人'}\n"
        f"摘要：{event.summary}"
    )
    notification_hub_factory = None
    if notification_hub is None and not callable(sender):
        from yolov8.core.notification_hub import NotificationHub

        notification_hub_factory = NotificationHub.instance

    def _state_changed(state):
        applied = apply_notification_delivery_state(event, state)
        if applied and callable(on_state_change):
            on_state_change(event, state)

    state = dispatch_notification(
        message=message,
        sender=sender,
        notification_hub=notification_hub,
        notification_hub_factory=notification_hub_factory,
        send_kwargs={
            "rule_id": event.event_id,
            "force": force,
            "rule_name": f"远程建议 SLA {event.event_type}",
            "triggered_at": event.created_at,
            "matched_classes": event.ticket_id,
            "clip_path": event.report_path or event.summary,
        },
        on_state_change=_state_changed,
    )
    return state.dispatch_accepted

def run_remote_advice_sla_followups(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
    reminder_hours: int = 2,
    notification_sender=None,
    notification_hub=None,
    config=None,
    create_escalation_ticket: bool = True,
    write_duty_report: bool = True,
) -> list[RemoteAdviceSLAEventRecord]:
    """针对远程建议转工单后的 SLA 执行提醒、催办与逾期升级。"""

    root = _get_project_root(project_root)
    now_dt = now or datetime.now()
    policy = NotificationDeliveryPolicy.from_config(config)
    now_text = _now_text(now_dt)
    reminder_threshold = max(int(reminder_hours or 1), 1)
    advice_path = _remote_assistance_path(root)
    advice_rows = _read_list_payload(advice_path, "advices")
    ticket_map = {item.ticket_id: item for item in list_alert_tickets(project_root=root)}
    existing_events = list_remote_advice_sla_events(project_root=root, limit=500)
    recovered = [
        item
        for item in existing_events
        if recover_stale_notification_delivery(
            item,
            policy=policy,
            now=now_dt,
        )
    ]
    existing_keys = {
        (item.advice_id, item.ticket_id, item.event_type, str(item.created_at)[:13])
        for item in existing_events
    }
    event_store = JsonListRecordStore(
        path=_remote_assistance_sla_path(root),
        collection="events",
        id_field="event_id",
        limit=500,
        sort_field="created_at",
    )
    report_dir = _ops_center_dir(root) / "remote_assistance_sla"
    report_dir.mkdir(parents=True, exist_ok=True)
    produced: list[RemoteAdviceSLAEventRecord] = []
    dirty_advices = False

    for index, row in enumerate(advice_rows):
        if not isinstance(row, dict):
            continue
        try:
            advice = RemoteAssistanceAdviceRecord(**row)
        except TypeError:
            continue
        due_dt = _parse_time(advice.sla_due_at)
        if due_dt is None or not advice.ticket_ids:
            continue
        open_tickets = [
            ticket_map[ticket_id]
            for ticket_id in advice.ticket_ids
            if ticket_id in ticket_map and ticket_map[ticket_id].status in {"待处理", "处理中"}
        ]
        row["last_sla_check_at"] = now_text
        if not open_tickets:
            row["last_sla_status"] = "已闭环"
            advice_rows[index] = row
            dirty_advices = True
            continue

        remaining_hours = (due_dt - now_dt).total_seconds() / 3600.0
        if remaining_hours <= 0:
            event_type = "逾期升级"
            advice_status = "已逾期升级"
            ticket_status = "已逾期升级"
        elif remaining_hours <= reminder_threshold:
            event_type = "催办" if any(int(getattr(ticket, "reminder_count", 0) or 0) > 0 for ticket in open_tickets) else "SLA提醒"
            advice_status = "SLA催办中" if event_type == "催办" else "SLA提醒中"
            ticket_status = "催办中" if event_type == "催办" else "提醒中"
        else:
            row["last_sla_status"] = "进行中"
            advice_rows[index] = row
            dirty_advices = True
            continue

        current_event_ids = [str(item) for item in row.get("sla_event_ids", []) if str(item).strip()]
        escalated_ids = [str(item) for item in row.get("escalated_ticket_ids", []) if str(item).strip()]
        for ticket in open_tickets:
            event_key = (advice.advice_id, ticket.ticket_id, event_type, now_text[:13])
            if event_key in existing_keys:
                continue
            summary = (
                f"{event_type}：工单 {ticket.ticket_id} 由 {ticket.assignee or advice.suggested_assignee or '现场负责人'} 负责，"
                f"SLA 截止 {advice.sla_due_at or '未设置'}"
            )
            event_id = f"remote_sla_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_sha1_text(ticket.ticket_id + advice.advice_id + event_type)[:6]}"
            report_path = report_dir / f"{event_id}.md"
            report_path.write_text(
                "\n".join(
                    [
                        "# 远程建议 SLA 联动记录",
                        "",
                        f"- 事件编号：{event_id}",
                        f"- 生成时间：{now_text}",
                        f"- 建议编号：{advice.advice_id}",
                        f"- 工单编号：{ticket.ticket_id}",
                        f"- 事件类型：{event_type}",
                        f"- 责任人：{ticket.assignee or advice.suggested_assignee or '现场负责人'}",
                        f"- 截止时间：{advice.sla_due_at or '未设置'}",
                        "",
                        "## 摘要",
                        f"- {summary}",
                    ]
                ).rstrip()
                + "\n",
                encoding="utf-8",
            )
            reminder_count = int(getattr(ticket, "reminder_count", 0) or 0)
            escalation_level = int(getattr(ticket, "escalation_level", 0) or 0)
            if event_type == "逾期升级":
                escalation_level += 1
                if ticket.ticket_id not in escalated_ids:
                    escalated_ids.append(ticket.ticket_id)
                update_alert_ticket(
                    ticket.ticket_id,
                    project_root=root,
                    status=ticket.status,
                    note=(str(ticket.note or "").rstrip() + f"\n[{event_type}] {summary}").strip(),
                    sla_status=ticket_status,
                    escalation_level=escalation_level,
                    escalated_at=now_text,
                )
                escalation_ticket = None
                if create_escalation_ticket:
                    escalation_ticket = create_alert_ticket(
                        {
                            "id": f"sla_escalation_{advice.advice_id}_{ticket.ticket_id}",
                            "rule_name": "远程建议 SLA 逾期升级",
                            "matched_classes": "SLA逾期",
                            "matched_count": 2,
                            "source_type": "remote_sla_escalation",
                            "source_ref_id": ticket.ticket_id,
                            "sla_status": "逾期升级",
                            "sla_due_at": advice.sla_due_at,
                        },
                        project_root=root,
                        assignee=ticket.assignee or advice.suggested_assignee or "",
                        note=f"{summary}\n原始建议：{advice.advice_id}\n原始工单：{ticket.ticket_id}",
                    )
            else:
                escalation_ticket = None
                update_alert_ticket(
                    ticket.ticket_id,
                    project_root=root,
                    status=ticket.status,
                    note=(str(ticket.note or "").rstrip() + f"\n[{event_type}] {summary}").strip(),
                    sla_status=ticket_status,
                    reminder_count=reminder_count + 1,
                    last_reminded_at=now_text,
                )
            event = RemoteAdviceSLAEventRecord(
                event_id=event_id,
                created_at=now_text,
                advice_id=advice.advice_id,
                ticket_id=ticket.ticket_id,
                event_type=event_type,
                status=ticket_status,
                assignee=ticket.assignee or advice.suggested_assignee or "",
                due_at=advice.sla_due_at,
                summary=summary,
                report_path=str(report_path),
                escalation_ticket_id=getattr(escalation_ticket, "ticket_id", "") if escalation_ticket else "",
            )
            current_event_ids.append(event.event_id)
            existing_keys.add(event_key)
            produced.append(event)

        row["sla_event_ids"] = list(dict.fromkeys(current_event_ids))
        row["last_sla_status"] = advice_status
        row["last_sla_check_at"] = now_text
        row["status"] = advice_status if row.get("ticket_ids") else row.get("status", advice_status)
        row["escalated_ticket_ids"] = list(dict.fromkeys(escalated_ids))
        advice_rows[index] = row
        dirty_advices = True

    delivery_candidates = [*recovered, *produced]
    if delivery_candidates:
        event_store.upsert_many(delivery_candidates)
    if dirty_advices:
        _write_list_payload(advice_path, "advices", advice_rows[:200])
    if produced and write_duty_report and any(item.event_type == "逾期升级" for item in produced):
        duty_report = generate_production_duty_daily_report(project_root=root, report_date=now_dt)
        duty_path = duty_report.markdown_path
        produced_ids = {item.event_id for item in produced if item.event_type == "逾期升级"}
        for item in produced:
            if item.event_id in produced_ids:
                item.duty_report_path = duty_path
        event_store.upsert_many(
            item for item in produced if item.event_id in produced_ids
        )
    recovered_ids = {event.event_id for event in recovered}
    for event in delivery_candidates:
        _send_sla_followup_notification(
            event,
            sender=notification_sender,
            notification_hub=notification_hub,
            force=event.event_id in recovered_ids,
            on_state_change=lambda updated, _state: event_store.upsert(updated),
        )
    return produced

def _same_day(text: str, day: str) -> bool:
    return str(text or "").startswith(day)

def list_production_duty_daily_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[ProductionDutyDailyReport]:
    """读取生产值班日报记录。"""

    records = _list_records_from_index(
        _production_duty_report_path(project_root),
        "reports",
        ProductionDutyDailyReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records

def generate_production_duty_daily_report(
    *,
    project_root: str | Path | None = None,
    report_date: str | datetime | None = None,
) -> ProductionDutyDailyReport:
    """汇总摄像头、告警、工单、模型、数据治理和运行守护风险，生成生产值班日报。"""

    root = _get_project_root(project_root)
    if isinstance(report_date, datetime):
        day = report_date.strftime("%Y-%m-%d")
    elif report_date:
        day = str(report_date)[:10]
    else:
        day = datetime.now().strftime("%Y-%m-%d")
    generated_at = _now_text()
    report_id = f"production_duty_{day.replace('-', '')}"

    policies = list_camera_inference_policies(project_root=root)
    tickets = [item for item in list_alert_tickets(project_root=root) if _same_day(item.created_at, day)]
    open_tickets = [item for item in tickets if item.status in {"待处理", "处理中"}]
    releases = [item for item in list_model_release_records(project_root=root) if _same_day(item.released_at, day)]
    governance = [item for item in list_dataset_governance_tasks(project_root=root) if _same_day(item.created_at, day)]
    guard_events = [item for item in list_runtime_guard_alert_events(project_root=root) if _same_day(item.created_at, day)]
    stability = [item for item in list_stability_inspections(project_root=root) if _same_day(item.checked_at, day)]
    sla_events = [item for item in list_remote_advice_sla_events(project_root=root) if _same_day(item.created_at, day)]
    sla_escalations = [item for item in sla_events if item.event_type == "逾期升级"]
    stability_risk_total = sum(1 for item in stability if int(item.error_count or 0) > 0)

    suggestions: list[str] = []
    if open_tickets:
        suggestions.append(f"今日仍有 {len(open_tickets)} 个未闭环工单，建议班末前完成处置或交接。")
    if guard_events:
        suggestions.append(f"今日运行守护触发 {len(guard_events)} 次联动，建议复核内存、线程和 FPS 趋势。")
    if releases:
        suggestions.append("今日有模型发布，请在运维闭环中心执行上线观察窗口评估。")
    if governance:
        suggestions.append("今日有数据治理任务，请确认修复后是否进入增量训练或主动学习池。")
    if sla_escalations:
        suggestions.append(f"今日远程建议 SLA 逾期升级 {len(sla_escalations)} 次，建议值班负责人完成催办和升级记录。")
    if not suggestions:
        suggestions.append("今日暂无明显未闭环风险，请保持运行守护采样和值班留档。")

    report_dir = _ops_center_dir(root) / "production_duty_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 生产值班日报",
        "",
        f"- 值班日期：{day}",
        f"- 生成时间：{generated_at}",
        f"- 摄像头策略总数：{len(policies)}",
        f"- 今日告警/工单：{len(tickets)}",
        f"- 未闭环工单：{len(open_tickets)}",
        f"- 今日模型发布：{len(releases)}",
        f"- 今日数据治理任务：{len(governance)}",
        f"- 运行守护联动：{len(guard_events)}",
        f"- 稳定性巡检风险：{stability_risk_total}",
        f"- SLA 联动：{len(sla_events)}",
        f"- SLA 逾期升级：{len(sla_escalations)}",
        "",
        "## 值班建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = ProductionDutyDailyReport(
        report_id=report_id,
        report_date=day,
        generated_at=generated_at,
        camera_total=len(policies),
        alert_total=len(tickets),
        open_ticket_total=len(open_tickets),
        model_release_total=len(releases),
        dataset_governance_total=len(governance),
        runtime_guard_total=len(guard_events),
        stability_risk_total=stability_risk_total,
        sla_event_total=len(sla_events),
        sla_escalation_total=len(sla_escalations),
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_production_duty_report_path(root), "reports")
    rows = [row for row in rows if not (isinstance(row, dict) and row.get("report_id") == report_id)]
    rows.insert(0, asdict(record))
    _write_list_payload(_production_duty_report_path(root), "reports", rows[:365])
    return record
