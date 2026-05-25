"""运维消息收件箱领域模块。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yolov8.utils.ops_feature_hub import OpsInboxMessage


class _HubProxy:
    def __getattr__(self, name: str):
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _HubProxy()

_PRESERVED_SCALAR_FIELDS = {
    "status",
    "converted_ticket_id",
    "ticket_id",
    "read_at",
    "priority",
    "priority_label",
    "duplicate_count",
    "reminder_count",
    "last_reminded_at",
    "push_status",
    "pushed_at",
    "updated_at",
}
_PRESERVED_LIST_FIELDS = {
    "merged_source_ids",
    "suggestions",
    "tags",
}


def __getattr__(name: str):
    if name == "OpsInboxMessage":
        return getattr(_hub, name)
    raise AttributeError(name)


def _dedupe_list(values: list[Any], *, limit: int | None = None) -> list[Any]:
    items = list(dict.fromkeys(values))
    return items[:limit] if limit is not None else items


def _normalize_health_prediction_title(row: dict[str, Any]) -> None:
    if str(row.get("source_type", "") or "") != "健康预测":
        return
    site_name = str(row.get("site_name", "") or row.get("site_id", "") or "").strip()
    title = str(row.get("title", "") or "")
    if "预警" not in title:
        row["title"] = f"{site_name or '站点'} 健康预测预警"


def _merge_existing_state(
    fresh_row: dict[str, Any],
    existing_row: dict[str, Any] | None,
) -> dict[str, Any]:
    if not existing_row:
        return fresh_row
    merged = dict(fresh_row)
    for field in _PRESERVED_SCALAR_FIELDS:
        if field not in existing_row:
            continue
        value = existing_row.get(field)
        if value in (None, "") and field not in {"priority", "duplicate_count", "reminder_count"}:
            continue
        merged[field] = value
    for field in _PRESERVED_LIST_FIELDS:
        existing_values = list(existing_row.get(field) or [])
        fresh_values = list(merged.get(field) or [])
        if field == "suggestions":
            merged[field] = _dedupe_list(existing_values + fresh_values, limit=8)
        else:
            merged[field] = _dedupe_list(existing_values + fresh_values)
    priority = int(merged.get("priority", fresh_row.get("priority", 5)) or 5)
    merged["priority"] = priority
    merged["priority_label"] = _hub._ops_inbox_priority_label(priority)
    return merged


def _build_additional_message_row(
    *,
    source_type: str,
    source_id: str,
    created_at: str,
    title: str,
    summary: str,
    severity: str,
    target_page: str,
    reference_path: str,
    tags: list[str],
    suggestions: list[str],
    site_id: str = "",
    site_name: str = "",
    camera_id: str = "",
    camera_label: str = "",
    ticket_id: str = "",
) -> dict[str, Any]:
    fingerprint = _hub._sha1_text("|".join([source_type, source_id, title, reference_path]))
    priority = _hub._ops_inbox_priority(
        source_type=source_type,
        severity=severity,
        title=title,
        summary=summary,
        failed_count=0,
    )
    return asdict(
        _hub.OpsInboxMessage(
            message_id=f"ops_inbox_{fingerprint[:18]}",
            created_at=created_at,
            updated_at=created_at,
            source_type=source_type,
            source_id=source_id,
            title=title,
            summary=summary,
            severity=severity,
            status="待办",
            target_page=target_page,
            site_id=site_id,
            site_name=site_name,
            camera_id=camera_id,
            camera_label=camera_label,
            ticket_id=ticket_id,
            reference_path=reference_path,
            priority=priority,
            priority_label=_hub._ops_inbox_priority_label(priority),
            fingerprint=fingerprint,
            tags=tags,
            suggestions=suggestions,
        )
    )


def sync_ops_message_inbox(
    *,
    project_root: str | Path | None = None,
    limit_per_source: int = 20,
) -> list[_hub.OpsInboxMessage]:
    root = _hub._get_project_root(project_root)
    existing_payloads = {
        str(row.get("message_id", "") or ""): dict(row)
        for row in _hub._read_list_payload(_hub._ops_inbox_path(root), "messages")
        if isinstance(row, dict) and str(row.get("message_id", "") or "").strip()
    }

    rows: list[dict[str, Any]] = []
    existing_ids: set[str] = set()

    for item in _hub._sync_ops_message_inbox_base(project_root=root, limit_per_source=limit_per_source):
        row = asdict(item)
        _normalize_health_prediction_title(row)
        message_id = str(row.get("message_id", "") or "")
        row = _merge_existing_state(row, existing_payloads.get(message_id))
        rows.append(row)
        existing_ids.add(message_id)

    def add_message(row: dict[str, Any]) -> None:
        message_id = str(row.get("message_id", "") or "")
        if not message_id:
            return
        merged = _merge_existing_state(row, existing_payloads.get(message_id))
        if message_id in existing_ids:
            for index, current in enumerate(rows):
                if str(current.get("message_id", "") or "") == message_id:
                    rows[index] = merged
                    break
            return
        rows.append(merged)
        existing_ids.add(message_id)

    for receipt in _hub.list_ops_report_receipts(project_root=root, limit=limit_per_source):
        add_message(
            _build_additional_message_row(
                source_type="报告回执",
                source_id=receipt.receipt_id,
                created_at=receipt.generated_at,
                title=f"{receipt.report_type} / {receipt.signoff_status}",
                summary=receipt.summary,
                severity="中" if receipt.signoff_status == "待签收" else "提醒",
                target_page="ops_governance_center",
                reference_path=receipt.report_path,
                tags=["报告回执", receipt.signoff_status],
                suggestions=["请确认已读、签收或催办。"],
                site_id=str(getattr(receipt, "site_id", "") or ""),
                site_name=str(getattr(receipt, "site_name", "") or ""),
            )
        )

    for followup in _hub.list_ops_capacity_followups(project_root=root, limit=limit_per_source):
        suggestion = str(getattr(followup, "suggestion", "") or "").strip()
        add_message(
            _build_additional_message_row(
                source_type="容量联动",
                source_id=followup.followup_id,
                created_at=followup.created_at,
                title=followup.title,
                summary=followup.summary,
                severity=followup.severity,
                target_page=followup.target_page,
                reference_path=followup.reference_path,
                tags=["容量联动", str(getattr(followup, "status", "") or "").strip()],
                suggestions=[suggestion] if suggestion else [],
                site_id=str(getattr(followup, "site_id", "") or ""),
                site_name=str(getattr(followup, "site_name", "") or ""),
                camera_id=str(getattr(followup, "camera_id", "") or ""),
                camera_label=str(getattr(followup, "camera_label", "") or ""),
                ticket_id=str(getattr(followup, "ticket_id", "") or ""),
            )
        )

    rows = sorted(
        rows,
        key=lambda item: _hub._sort_time_key(str(item.get("created_at", "") or "")),
        reverse=True,
    )
    _hub._write_list_payload(_hub._ops_inbox_path(root), "messages", rows[:400])
    messages: list[_hub.OpsInboxMessage] = []
    for row in rows[:400]:
        try:
            messages.append(_hub.OpsInboxMessage(**row))
        except TypeError:
            continue
    return messages


def list_ops_inbox_messages(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    source_type: str | None = None,
    priority_max: int | None = None,
    limit: int | None = None,
    auto_sync: bool = True,
) -> list[_hub.OpsInboxMessage]:
    root = _hub._get_project_root(project_root)
    if auto_sync:
        sync_ops_message_inbox(project_root=root)
    records = [
        _hub.OpsInboxMessage(**row)
        for row in _hub._read_list_payload(_hub._ops_inbox_path(root), "messages")
        if isinstance(row, dict)
    ]
    if status and status not in {"全部", "all"}:
        records = [item for item in records if item.status == status]
    if source_type and source_type not in {"全部", "all"}:
        records = [item for item in records if item.source_type == source_type]
    if priority_max is not None:
        records = [item for item in records if int(item.priority or 5) <= int(priority_max)]
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def update_ops_inbox_message(
    message_id: str,
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    converted_ticket_id: str | None = None,
    priority: int | None = None,
) -> _hub.OpsInboxMessage:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_inbox_path(root), "messages")
    now_text = _hub._now_text()
    for row in rows:
        if not isinstance(row, dict) or str(row.get("message_id", "") or "") != str(message_id):
            continue
        if status is not None:
            normalized = _hub._normalize_ops_inbox_status(status)
            row["status"] = normalized
            if normalized in {"已读", "已转工单"} and not row.get("read_at"):
                row["read_at"] = now_text
        if converted_ticket_id is not None:
            row["converted_ticket_id"] = str(converted_ticket_id or "")
            if converted_ticket_id:
                row["status"] = "已转工单"
                row.setdefault("read_at", now_text)
        if priority is not None:
            priority_value = max(int(priority), 1)
            row["priority"] = priority_value
            row["priority_label"] = _hub._ops_inbox_priority_label(priority_value)
        row["updated_at"] = now_text
        _hub._write_list_payload(_hub._ops_inbox_path(root), "messages", rows)
        return _hub.OpsInboxMessage(**row)
    raise KeyError(f"未找到运维消息：{message_id}")


def bulk_update_ops_inbox_messages(
    message_ids: list[str],
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    priority: int | None = None,
) -> list[_hub.OpsInboxMessage]:
    updated: list[_hub.OpsInboxMessage] = []
    for message_id in list(dict.fromkeys(message_ids)):
        if not message_id:
            continue
        updated.append(
            update_ops_inbox_message(
                message_id,
                project_root=project_root,
                status=status,
                priority=priority,
            )
        )
    return updated


def remind_ops_inbox_messages(
    message_ids: list[str],
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> list[_hub.OpsInboxMessage]:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_inbox_path(root), "messages")
    now_text = _hub._now_text()
    targets = {str(item) for item in message_ids if str(item)}
    updated: list[_hub.OpsInboxMessage] = []
    for row in rows:
        if not isinstance(row, dict) or str(row.get("message_id", "") or "") not in targets:
            continue
        row["reminder_count"] = int(row.get("reminder_count", 0) or 0) + 1
        row["last_reminded_at"] = now_text
        row["push_status"] = "已催办"
        suggestions = list(row.get("suggestions") or [])
        if note:
            suggestions.insert(0, f"催办备注：{note}")
        row["suggestions"] = _dedupe_list(suggestions, limit=8)
        row["updated_at"] = now_text
        updated.append(_hub.OpsInboxMessage(**row))
    _hub._write_list_payload(_hub._ops_inbox_path(root), "messages", rows)
    return updated


def merge_duplicate_ops_inbox_messages(
    *,
    project_root: str | Path | None = None,
) -> list[_hub.OpsInboxMessage]:
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_inbox_path(root), "messages")
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        fingerprint = str(row.get("fingerprint", "") or row.get("message_id", ""))
        current = grouped.get(fingerprint)
        if current is None:
            grouped[fingerprint] = dict(row)
            continue
        current["duplicate_count"] = int(current.get("duplicate_count", 1) or 1) + int(row.get("duplicate_count", 1) or 1)
        current["merged_source_ids"] = _dedupe_list(
            list(current.get("merged_source_ids") or []) + list(row.get("merged_source_ids") or [])
        )
        current["suggestions"] = _dedupe_list(
            list(current.get("suggestions") or []) + list(row.get("suggestions") or []),
            limit=8,
        )
        if len(str(row.get("summary", "") or "")) > len(str(current.get("summary", "") or "")):
            current["summary"] = row.get("summary", current.get("summary", ""))
        if int(row.get("priority", 5) or 5) < int(current.get("priority", 5) or 5):
            current["priority"] = int(row.get("priority", 5) or 5)
            current["priority_label"] = _hub._ops_inbox_priority_label(int(current["priority"]))
    merged_rows = sorted(
        grouped.values(),
        key=lambda item: _hub._sort_time_key(str(item.get("created_at", "") or "")),
        reverse=True,
    )
    _hub._write_list_payload(_hub._ops_inbox_path(root), "messages", merged_rows[:400])
    return [_hub.OpsInboxMessage(**row) for row in merged_rows]


def convert_ops_inbox_message_to_ticket(
    message_id: str,
    *,
    project_root: str | Path | None = None,
    assignee: str = "现场负责人",
) -> _hub.OpsInboxMessage:
    root = _hub._get_project_root(project_root)
    messages = list_ops_inbox_messages(project_root=root, auto_sync=True)
    message = next((item for item in messages if item.message_id == message_id), None)
    if message is None:
        raise KeyError(f"未找到运维消息：{message_id}")
    if message.converted_ticket_id:
        return update_ops_inbox_message(
            message_id,
            project_root=root,
            status="已转工单",
            converted_ticket_id=message.converted_ticket_id,
        )
    ticket = _hub.create_alert_ticket(
        {
            "id": message.source_id,
            "rule_name": message.source_type,
            "camera_id": message.camera_id,
            "matched_classes": message.site_name or message.camera_label or message.source_type,
            "matched_count": 2 if message.severity == "高" else 1,
            "clip_path": message.reference_path,
            "actions_executed": message.summary,
            "source_type": "ops_inbox",
            "source_ref_id": message.message_id,
        },
        project_root=root,
        assignee=assignee,
        note=message.summary,
    )
    return update_ops_inbox_message(
        message_id,
        project_root=root,
        status="已转工单",
        converted_ticket_id=ticket.ticket_id,
    )


__all__ = [
    "OpsInboxMessage",
    "sync_ops_message_inbox",
    "list_ops_inbox_messages",
    "update_ops_inbox_message",
    "bulk_update_ops_inbox_messages",
    "remind_ops_inbox_messages",
    "merge_duplicate_ops_inbox_messages",
    "convert_ops_inbox_message_to_ticket",
]
