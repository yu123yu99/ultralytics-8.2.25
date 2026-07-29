"""Thread-safe persistence for asynchronous ops notification records."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from yolov8.apps.notification_delivery import notification_attempt_sort_key
from yolov8.utils.ops_feature_hub_compat_state import (
    _read_list_payload,
    _write_list_payload,
)


_STORE_LOCK = threading.RLock()
_DELIVERY_FIELDS = (
    "notification_dispatch_accepted",
    "notification_pending",
    "notification_sent",
    "notification_channel_results",
    "notification_error",
    "notification_completed_at",
    "notification_attempt_id",
    "notification_attempt_started_at",
)


def _record_payload(record: Any) -> dict[str, Any]:
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)
    if isinstance(record, Mapping):
        return dict(record)
    raise TypeError("record must be a dataclass instance or mapping")


def _has_delivery_state(row: Mapping[str, Any]) -> bool:
    return any(
        bool(row.get(field))
        for field in _DELIVERY_FIELDS
    )


def _preserve_newer_delivery_state(
    incoming: dict[str, Any],
    current: Mapping[str, Any],
) -> None:
    """Keep an async result when a stale base snapshot has no delivery state."""
    incoming_started = notification_attempt_sort_key(
        incoming.get("notification_attempt_started_at", "")
    )
    current_started = notification_attempt_sort_key(
        current.get("notification_attempt_started_at", "")
    )
    current_is_terminal = bool(
        current.get("notification_completed_at")
    ) and not bool(current.get("notification_pending"))
    if current_started > incoming_started:
        for field in _DELIVERY_FIELDS:
            if field in current:
                incoming[field] = current[field]
        return
    if (
        current_started
        and current_started == incoming_started
        and current_is_terminal
        and bool(incoming.get("notification_pending"))
    ):
        for field in _DELIVERY_FIELDS:
            if field in current:
                incoming[field] = current[field]
        return
    if _has_delivery_state(incoming) or not _has_delivery_state(current):
        return
    for field in _DELIVERY_FIELDS:
        if field in current:
            incoming[field] = current[field]


@dataclass(frozen=True, slots=True)
class JsonListRecordStore:
    """Upsert dataclass records in one JSON list collection under a shared lock."""

    path: Path
    collection: str
    id_field: str
    limit: int
    sort_field: str = ""

    def __post_init__(self) -> None:
        if not self.collection.strip() or not self.id_field.strip():
            raise ValueError("collection and id_field must be non-empty")
        if self.limit <= 0:
            raise ValueError("limit must be positive")

    def upsert(self, record: Any) -> None:
        self.upsert_many((record,))

    def upsert_many(self, records: Iterable[Any]) -> None:
        incoming_rows = [_record_payload(record) for record in records]
        if not incoming_rows:
            return
        for row in incoming_rows:
            if not str(row.get(self.id_field, "") or "").strip():
                raise ValueError(f"record is missing {self.id_field}")

        with _STORE_LOCK:
            current_rows = _read_list_payload(self.path, self.collection)
            positions = {
                str(row.get(self.id_field, "")): index
                for index, row in enumerate(current_rows)
                if isinstance(row, dict) and str(row.get(self.id_field, ""))
            }
            for incoming in incoming_rows:
                identifier = str(incoming[self.id_field])
                position = positions.get(identifier)
                if position is None:
                    current_rows.insert(0, incoming)
                    positions = {
                        str(row.get(self.id_field, "")): index
                        for index, row in enumerate(current_rows)
                        if isinstance(row, dict) and str(row.get(self.id_field, ""))
                    }
                    continue
                current = current_rows[position]
                if isinstance(current, Mapping):
                    _preserve_newer_delivery_state(incoming, current)
                current_rows[position] = incoming

            if self.sort_field:
                current_rows.sort(
                    key=lambda row: str(row.get(self.sort_field, ""))
                    if isinstance(row, Mapping)
                    else "",
                    reverse=True,
                )
            _write_list_payload(
                self.path,
                self.collection,
                current_rows[: self.limit],
            )


__all__ = ["JsonListRecordStore"]
