"""Alert ticket storage and summary helpers."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    AlertTicketRecord,
    Any,
    Path,
    _ALERT_TICKET_FILE,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _read_list_payload,
    _sha1_text,
    _write_list_payload,
    asdict,
    datetime,
    json,
)

__all__ = [
    "create_alert_ticket",
    "list_alert_tickets",
    "update_alert_ticket",
    "build_alert_ticket_summary",
]

_COMPAT_NAMES = (
    "AlertTicketRecord",
    "Any",
    "Path",
    "_ALERT_TICKET_FILE",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_read_list_payload",
    "_sha1_text",
    "_write_list_payload",
    "asdict",
    "datetime",
    "json",
)

def _ticket_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _ALERT_TICKET_FILE

def create_alert_ticket(
    alert_event: dict[str, Any],
    *,
    project_root: str | Path | None = None,
    assignee: str = "",
    note: str = "",
) -> AlertTicketRecord:
    alert_id = str(alert_event.get("id", "") or _sha1_text(json.dumps(alert_event, ensure_ascii=False, sort_keys=True))[:12])
    path = _ticket_path(project_root)
    rows = _read_list_payload(path, "tickets")
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("alert_id", "")) == alert_id and str(row.get("status", "")) in ("待处理", "处理中"):
            return AlertTicketRecord(**row)

    now_text = _now_text()
    ticket = AlertTicketRecord(
        ticket_id=f"ticket_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{alert_id[:6]}",
        alert_id=alert_id,
        created_at=now_text,
        updated_at=now_text,
        rule_name=str(alert_event.get("rule_name", "") or ""),
        camera_id=str(alert_event.get("camera", "") or alert_event.get("camera_id", "") or ""),
        category=str(alert_event.get("matched_classes", "") or ""),
        severity="高" if int(alert_event.get("matched_count", 0) or 0) >= 2 else "中",
        assignee=assignee,
        clip_path=str(alert_event.get("clip_path", "") or ""),
        screenshot_path=str(alert_event.get("screenshot_path", "") or ""),
        note=note or str(alert_event.get("actions_executed", "") or ""),
        source_type=str(alert_event.get("source_type", "") or ""),
        source_ref_id=str(alert_event.get("source_ref_id", "") or ""),
        template_name=str(alert_event.get("template_name", "") or ""),
        sla_due_at=str(alert_event.get("sla_due_at", "") or ""),
        sla_status=str(alert_event.get("sla_status", "") or ""),
    )
    rows.insert(0, asdict(ticket))
    _write_list_payload(path, "tickets", rows[:500])
    return ticket

def list_alert_tickets(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
) -> list[AlertTicketRecord]:
    rows = _read_list_payload(_ticket_path(project_root), "tickets")
    records: list[AlertTicketRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            record = AlertTicketRecord(**row)
        except TypeError:
            continue
        if status and record.status != status:
            continue
        records.append(record)
    return sorted(records, key=lambda item: item.updated_at, reverse=True)

def update_alert_ticket(
    ticket_id: str,
    *,
    status: str,
    project_root: str | Path | None = None,
    assignee: str | None = None,
    note: str | None = None,
    review_report_path: str | Path | None = None,
    is_false_positive: bool | None = None,
    sla_status: str | None = None,
    reminder_count: int | None = None,
    last_reminded_at: str | None = None,
    escalation_level: int | None = None,
    escalated_at: str | None = None,
) -> AlertTicketRecord:
    path = _ticket_path(project_root)
    rows = _read_list_payload(path, "tickets")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("ticket_id", "")) != str(ticket_id):
            continue
        row["status"] = status
        row["updated_at"] = _now_text()
        if assignee is not None:
            row["assignee"] = assignee
        if note is not None:
            row["note"] = note
        if review_report_path is not None:
            row["review_report_path"] = _normalize_path_text(review_report_path)
        if is_false_positive is not None:
            row["is_false_positive"] = bool(is_false_positive)
        if sla_status is not None:
            row["sla_status"] = str(sla_status)
        if reminder_count is not None:
            row["reminder_count"] = int(reminder_count)
        if last_reminded_at is not None:
            row["last_reminded_at"] = str(last_reminded_at)
        if escalation_level is not None:
            row["escalation_level"] = int(escalation_level)
        if escalated_at is not None:
            row["escalated_at"] = str(escalated_at)
        rows[index] = row
        _write_list_payload(path, "tickets", rows)
        return AlertTicketRecord(**row)
    raise ValueError(f"未找到工单: {ticket_id}")

def build_alert_ticket_summary(records: list[AlertTicketRecord]) -> str:
    if isinstance(records, AlertTicketRecord):
        return (
            f"工单 {records.ticket_id} | 告警 {records.alert_id} | 状态 {records.status} | "
            f"严重级 {records.severity} | 负责人 {records.assignee or '未分配'}"
        )
    if not records:
        return "当前没有处置工单记录。"
    open_count = sum(1 for item in records if item.status in ("待处理", "处理中"))
    closed_count = sum(1 for item in records if item.status == "已处置")
    false_count = sum(1 for item in records if item.is_false_positive or item.status == "误报关闭")
    reviewed_count = sum(1 for item in records if item.review_report_path)
    return (
        f"工单总数 {len(records)} | 待处理 {open_count} | 已处置 {closed_count} | "
        f"误报关闭 {false_count} | 已复盘 {reviewed_count}"
    )
