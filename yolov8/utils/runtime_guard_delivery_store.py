"""Transactional Runtime Guard delivery store with legacy JSON migration."""

from __future__ import annotations

import threading
from dataclasses import fields
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat_paths import _ops_center_dir
from yolov8.utils.ops_feature_hub_compat_state import (
    _mark_ops_ledger_sync_pending_for_path,
    _read_list_payload,
)
from yolov8.utils.ops_feature_hub_constants import (
    _RUNTIME_GUARD_DELIVERY_FILE,
)
from yolov8.utils.ops_feature_hub_records_runtime import (
    RuntimeGuardNotificationDeliveryRecord,
)
from yolov8.utils.runtime_guard_delivery_sqlite import (
    RuntimeGuardDeliveryRepository,
)
from yolov8.utils.runtime_guard_delivery_maintenance import (
    prepare_runtime_guard_delivery_database,
    runtime_guard_delivery_db_path as _runtime_guard_delivery_db_path,
)
from yolov8.utils.runtime_resource_snapshot import config_float, config_int, config_value

_DELIVERY_LOCK = threading.RLock()
_INITIALIZED_DATABASES: set[Path] = set()
_LEGACY_FIELDS = {item.name for item in fields(RuntimeGuardNotificationDeliveryRecord)}


def _runtime_guard_delivery_path(
    project_root: str | Path | None = None,
) -> Path:
    """Legacy JSON path retained as a non-destructive migration source."""
    return _ops_center_dir(project_root) / _RUNTIME_GUARD_DELIVERY_FILE


def _config_bool(config: Any, key: str, default: bool) -> bool:
    value = config_value(config, key, default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return default
    return bool(value)


def _legacy_records(path: Path) -> list[RuntimeGuardNotificationDeliveryRecord]:
    records: list[RuntimeGuardNotificationDeliveryRecord] = []
    for row in _read_list_payload(path, "deliveries"):
        if not isinstance(row, dict):
            continue
        normalized = {key: value for key, value in row.items() if key in _LEGACY_FIELDS}
        try:
            records.append(RuntimeGuardNotificationDeliveryRecord(**normalized))
        except (TypeError, ValueError):
            continue
    return records


def _legacy_signature(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return ""
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _repository(
    project_root: str | Path | None,
    *,
    config: Any,
    history_limit: int | None = None,
) -> RuntimeGuardDeliveryRepository:
    db_path = _runtime_guard_delivery_db_path(project_root, config=config)
    repository = RuntimeGuardDeliveryRepository(
        db_path,
        busy_timeout_ms=max(
            config_int(
                config,
                "runtime_guard.notification_delivery_sqlite_busy_timeout_ms",
                5000,
            ),
            0,
        ),
        operation_lock_timeout_seconds=max(
            config_float(
                config,
                "runtime_guard.notification_delivery_operation_lock_timeout_seconds",
                30.0,
            ),
            0.0,
        ),
        operation_lock_poll_seconds=max(
            config_float(
                config,
                "runtime_guard.notification_delivery_operation_lock_poll_seconds",
                0.05,
            ),
            0.001,
        ),
    )
    with _DELIVERY_LOCK, repository.operation_lock():
        resolved_path = db_path.resolve()
        if resolved_path not in _INITIALIZED_DATABASES or not db_path.is_file():
            recovery = prepare_runtime_guard_delivery_database(
                db_path,
                project_root=project_root,
                config=config,
            )
            repository.initialize()
            if recovery["action"]:
                repository.set_metadata(
                    "last_recovery_action",
                    recovery["action"],
                )
                repository.set_metadata(
                    "last_recovery_at",
                    recovery["recovery_at"],
                )
                repository.set_metadata(
                    "last_recovery_error",
                    recovery["error"],
                )
                repository.set_metadata(
                    "last_quarantine_path",
                    recovery["quarantine_path"],
                )
                repository.set_metadata(
                    "last_restored_from",
                    recovery["restored_from"],
                )
            _INITIALIZED_DATABASES.add(resolved_path)
        if _config_bool(
            config,
            "runtime_guard.notification_delivery_migrate_legacy_json",
            True,
        ):
            legacy_path = _runtime_guard_delivery_path(project_root)
            signature = _legacy_signature(legacy_path)
            if signature and repository.metadata_value("legacy_json_signature") != signature:
                imported = repository.import_legacy(
                    reversed(_legacy_records(legacy_path)),
                    source_signature=signature,
                    history_limit=max(
                        int(
                            history_limit
                            or config_int(
                                config,
                                "runtime_guard.notification_delivery_history_limit",
                                5000,
                            )
                        ),
                        1,
                    ),
                )
                if imported:
                    _mark_ops_ledger_sync_pending_for_path(
                        db_path,
                        reason="运行守护投递历史迁移",
                    )
    return repository


def append_runtime_guard_notification_delivery(
    record: RuntimeGuardNotificationDeliveryRecord,
    *,
    project_root: str | Path | None = None,
    history_limit: int,
    config: Any = None,
) -> RuntimeGuardNotificationDeliveryRecord:
    """Insert one immutable attempt transactionally and enforce retention."""
    repository = _repository(
        project_root,
        config=config,
        history_limit=history_limit,
    )
    if repository.insert(record, history_limit=max(int(history_limit), 1)):
        _mark_ops_ledger_sync_pending_for_path(
            repository.db_path,
            reason="运行守护通知投递",
        )
    return record


def list_runtime_guard_notification_deliveries(
    *,
    project_root: str | Path | None = None,
    event_id: str | None = None,
    status: str | None = None,
    channel: str | None = None,
    limit: int | None = None,
    config: Any = None,
) -> list[RuntimeGuardNotificationDeliveryRecord]:
    """Query attempts newest first using indexed event/status/channel filters."""
    repository = _repository(project_root, config=config)
    return repository.list(
        event_id=str(event_id or "").strip(),
        status=str(status or "").strip(),
        channel=str(channel or "").strip().lower(),
        limit=limit,
    )


__all__ = [
    "_runtime_guard_delivery_db_path",
    "_runtime_guard_delivery_path",
    "append_runtime_guard_notification_delivery",
    "list_runtime_guard_notification_deliveries",
]
