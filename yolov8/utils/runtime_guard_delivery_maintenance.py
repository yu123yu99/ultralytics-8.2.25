"""Maintenance, backup, health, and recovery for Runtime Guard delivery SQLite."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat_paths import _ops_center_dir
from yolov8.utils.ops_feature_hub_compat_state import (
    _read_list_payload,
    _write_list_payload,
)
from yolov8.utils.ops_feature_hub_constants import _RUNTIME_GUARD_DELIVERY_DB_FILE
from yolov8.utils.ops_operator import resolve_ops_operator
from yolov8.utils.runtime_guard_delivery_sqlite import (
    CURRENT_SCHEMA_VERSION,
    RuntimeGuardDeliveryRepository,
)
from yolov8.utils.runtime_guard_delivery_lock import (
    runtime_guard_delivery_operation_lock,
)
from yolov8.utils.runtime_resource_snapshot import config_float, config_int, config_value

logger = logging.getLogger(__name__)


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


def _safe_name(value: object, default: str) -> str:
    name = Path(str(value or default).strip()).name
    return default if name in {"", ".", ".."} else name


def runtime_guard_delivery_db_path(
    project_root: str | Path | None = None,
    *,
    config: Any = None,
) -> Path:
    filename = _safe_name(
        config_value(
            config,
            "runtime_guard.notification_delivery_db_filename",
            _RUNTIME_GUARD_DELIVERY_DB_FILE,
        ),
        _RUNTIME_GUARD_DELIVERY_DB_FILE,
    )
    return _ops_center_dir(project_root) / filename


@dataclass(frozen=True, slots=True)
class RuntimeGuardDeliveryMaintenancePolicy:
    busy_timeout_ms: int
    operation_lock_timeout_seconds: float
    operation_lock_poll_seconds: float
    restore_require_preview_token: bool
    recovery_audit_history_limit: int
    recovery_audit_filename: str
    integrity_check_on_startup: bool
    auto_restore_enabled: bool
    auto_backup_enabled: bool
    backup_interval_minutes: float
    backup_retention_count: int
    backup_dirname: str
    checkpoint_interval_minutes: float
    checkpoint_mode: str
    vacuum_min_reclaim_mb: float
    vacuum_min_free_ratio: float

    @classmethod
    def from_config(cls, config: Any = None):
        checkpoint_mode = (
            str(
                config_value(
                    config,
                    "runtime_guard.notification_delivery_checkpoint_mode",
                    "PASSIVE",
                )
                or "PASSIVE"
            )
            .strip()
            .upper()
        )
        if checkpoint_mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            checkpoint_mode = "PASSIVE"
        return cls(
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
            restore_require_preview_token=_config_bool(
                config,
                "runtime_guard.notification_delivery_restore_require_preview_token",
                True,
            ),
            recovery_audit_history_limit=max(
                config_int(
                    config,
                    "runtime_guard.notification_delivery_recovery_audit_history_limit",
                    200,
                ),
                1,
            ),
            recovery_audit_filename=_safe_name(
                config_value(
                    config,
                    "runtime_guard.notification_delivery_recovery_audit_filename",
                    "runtime_guard_delivery_recovery_audit.json",
                ),
                "runtime_guard_delivery_recovery_audit.json",
            ),
            integrity_check_on_startup=_config_bool(
                config,
                "runtime_guard.notification_delivery_integrity_check_on_startup",
                True,
            ),
            auto_restore_enabled=_config_bool(
                config,
                "runtime_guard.notification_delivery_auto_restore_enabled",
                True,
            ),
            auto_backup_enabled=_config_bool(
                config,
                "runtime_guard.notification_delivery_auto_backup_enabled",
                True,
            ),
            backup_interval_minutes=max(
                config_float(
                    config,
                    "runtime_guard.notification_delivery_backup_interval_minutes",
                    60.0,
                ),
                1.0,
            ),
            backup_retention_count=max(
                config_int(
                    config,
                    "runtime_guard.notification_delivery_backup_retention_count",
                    24,
                ),
                1,
            ),
            backup_dirname=_safe_name(
                config_value(
                    config,
                    "runtime_guard.notification_delivery_backup_dirname",
                    "runtime_guard_delivery_backups",
                ),
                "runtime_guard_delivery_backups",
            ),
            checkpoint_interval_minutes=max(
                config_float(
                    config,
                    "runtime_guard.notification_delivery_checkpoint_interval_minutes",
                    15.0,
                ),
                1.0,
            ),
            checkpoint_mode=checkpoint_mode,
            vacuum_min_reclaim_mb=max(
                config_float(
                    config,
                    "runtime_guard.notification_delivery_vacuum_min_reclaim_mb",
                    64.0,
                ),
                0.0,
            ),
            vacuum_min_free_ratio=min(
                max(
                    config_float(
                        config,
                        "runtime_guard.notification_delivery_vacuum_min_free_ratio",
                        0.25,
                    ),
                    0.0,
                ),
                1.0,
            ),
        )

    def backup_dir(self, project_root: str | Path | None = None) -> Path:
        return _ops_center_dir(project_root) / self.backup_dirname

    def recovery_audit_path(
        self,
        project_root: str | Path | None = None,
    ) -> Path:
        return _ops_center_dir(project_root) / self.recovery_audit_filename

    def repository(self, db_path: Path) -> RuntimeGuardDeliveryRepository:
        return RuntimeGuardDeliveryRepository(
            db_path,
            busy_timeout_ms=self.busy_timeout_ms,
            operation_lock_timeout_seconds=self.operation_lock_timeout_seconds,
            operation_lock_poll_seconds=self.operation_lock_poll_seconds,
        )


class StaleRuntimeGuardDeliveryPreviewError(RuntimeError):
    """Raised when delivery state changed after a restore preview was created."""


def _now_text(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def _parse_time(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _is_due(last_value: object, interval_minutes: float, now: datetime) -> bool:
    last_at = _parse_time(last_value)
    return last_at is None or now - last_at >= timedelta(minutes=interval_minutes)


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _delivery_state_fingerprint(
    *,
    integrity: str,
    summary: dict[str, Any],
    delivery_ids: set[str],
) -> str:
    return _canonical_sha256(
        {
            "integrity": integrity,
            "schema_version": int(summary.get("schema_version", 0) or 0),
            "delivery_count": int(summary.get("delivery_count", 0) or 0),
            "channel_count": int(summary.get("channel_count", 0) or 0),
            "last_completed_at": str(summary.get("last_completed_at", "") or ""),
            "delivery_ids": sorted(delivery_ids),
        }
    )


def list_runtime_guard_delivery_recovery_audits(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """List newest restore attempts from the independent recovery audit store."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    audit_path = policy.recovery_audit_path(project_root)
    normalized_limit = max(
        min(
            int(limit or policy.recovery_audit_history_limit),
            policy.recovery_audit_history_limit,
        ),
        1,
    )
    with runtime_guard_delivery_operation_lock(
        audit_path,
        timeout_seconds=policy.operation_lock_timeout_seconds,
        poll_seconds=policy.operation_lock_poll_seconds,
    ):
        rows = _read_list_payload(audit_path, "records")
    return [dict(row) for row in rows[:normalized_limit] if isinstance(row, dict)]


def _append_recovery_audit(
    record: dict[str, Any],
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
) -> str:
    audit_path = policy.recovery_audit_path(project_root)
    audit_id = str(record.get("audit_id", "") or uuid.uuid4().hex)
    payload = {**record, "audit_id": audit_id}
    with runtime_guard_delivery_operation_lock(
        audit_path,
        timeout_seconds=policy.operation_lock_timeout_seconds,
        poll_seconds=policy.operation_lock_poll_seconds,
    ):
        rows = _read_list_payload(audit_path, "records")
        rows.insert(0, payload)
        _write_list_payload(
            audit_path,
            "records",
            rows[: policy.recovery_audit_history_limit],
        )
    return audit_id


def _safe_append_recovery_audit(
    record: dict[str, Any],
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
) -> str:
    try:
        return _append_recovery_audit(
            record,
            policy,
            project_root=project_root,
        )
    except Exception as exc:
        logger.error("Delivery recovery audit write failed: %s", exc, exc_info=True)
        return ""


def _file_size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _integrity_for_path(path: Path, *, quick: bool = True) -> str:
    if not path.is_file():
        return "missing"
    pragma = "quick_check" if quick else "integrity_check"
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2.0) as connection:
            rows = connection.execute(f"PRAGMA {pragma}").fetchall()
    except (OSError, sqlite3.DatabaseError) as exc:
        return f"error: {exc}"
    messages = [str(row[0] or "") for row in rows]
    return "ok" if messages == ["ok"] else "; ".join(messages)


def _backup_files(backup_dir: Path) -> list[Path]:
    if not backup_dir.is_dir():
        return []
    return sorted(
        (path for path in backup_dir.glob("runtime_guard_delivery_*.sqlite3") if path.is_file()),
        key=lambda path: path.name,
        reverse=True,
    )


def _checksum_path(backup_path: Path) -> Path:
    return backup_path.with_suffix(backup_path.suffix + ".sha256")


def _database_summary(path: Path, *, include_ids: bool = False) -> dict[str, Any]:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=2.0) as connection:
        tables = {
            str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        schema_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if "runtime_guard_delivery_meta" in tables:
            row = connection.execute(
                "SELECT value FROM runtime_guard_delivery_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                try:
                    schema_version = int(row[0])
                except (TypeError, ValueError, OverflowError):
                    pass
        delivery_count = 0
        first_completed_at = ""
        last_completed_at = ""
        delivery_ids: set[str] = set()
        if "runtime_guard_deliveries" in tables:
            row = connection.execute(
                "SELECT COUNT(*), MIN(completed_at), MAX(completed_at) " "FROM runtime_guard_deliveries"
            ).fetchone()
            delivery_count = int(row[0] or 0)
            first_completed_at = str(row[1] or "")
            last_completed_at = str(row[2] or "")
            if include_ids:
                delivery_ids = {
                    str(item[0])
                    for item in connection.execute("SELECT delivery_id FROM runtime_guard_deliveries").fetchall()
                }
        channel_count = 0
        if "runtime_guard_delivery_channels" in tables:
            channel_count = int(
                connection.execute("SELECT COUNT(*) FROM runtime_guard_delivery_channels").fetchone()[0]
            )
        journal_mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0] or "")
    return {
        "schema_version": schema_version,
        "delivery_count": delivery_count,
        "channel_count": channel_count,
        "first_completed_at": first_completed_at,
        "last_completed_at": last_completed_at,
        "journal_mode": journal_mode,
        "delivery_ids": delivery_ids,
    }


def _checksum_inspection(backup_path: Path) -> tuple[str, str, str]:
    checksum_path = _checksum_path(backup_path)
    if not checksum_path.is_file():
        return "missing", "", "校验和文件缺失"
    try:
        parts = checksum_path.read_text(encoding="ascii").strip().split()
        expected = parts[0].lower()
        if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
            raise ValueError("校验和格式无效")
        actual = _sha256(backup_path)
    except (IndexError, OSError, UnicodeError, ValueError) as exc:
        return "unreadable", "", f"备份校验和不可读：{exc}"
    if expected != actual:
        return "mismatch", actual, "备份校验和不匹配"
    return "verified", actual, ""


def _backup_created_at(backup_path: Path) -> tuple[str, str]:
    prefix = "runtime_guard_delivery_"
    value = backup_path.stem[len(prefix) :] if backup_path.stem.startswith(prefix) else ""
    timestamp_text = value[:22]
    backup_kind = value[23:] if len(value) > 23 else "scheduled"
    try:
        created_at = datetime.strptime(timestamp_text, "%Y%m%d_%H%M%S_%f")
    except ValueError:
        created_at = datetime.fromtimestamp(backup_path.stat().st_mtime)
    return _now_text(created_at), backup_kind or "scheduled"


def _inspect_backup(backup_path: Path, *, include_ids: bool = False) -> dict[str, Any]:
    created_at, backup_kind = _backup_created_at(backup_path)
    integrity = _integrity_for_path(backup_path, quick=False)
    checksum_status, checksum_sha256, checksum_error = _checksum_inspection(backup_path)
    summary: dict[str, Any] = {
        "schema_version": 0,
        "delivery_count": 0,
        "channel_count": 0,
        "first_completed_at": "",
        "last_completed_at": "",
        "journal_mode": "",
        "delivery_ids": set(),
    }
    errors: list[str] = []
    if integrity != "ok":
        errors.append(f"备份完整性失败：{integrity}")
    else:
        try:
            summary = _database_summary(backup_path, include_ids=include_ids)
        except (OSError, sqlite3.DatabaseError) as exc:
            errors.append(f"备份元数据读取失败：{exc}")
    schema_version = int(summary["schema_version"])
    if schema_version > CURRENT_SCHEMA_VERSION:
        errors.append(f"备份 Schema {schema_version} 高于当前支持版本 {CURRENT_SCHEMA_VERSION}")
    if checksum_error and checksum_status != "missing":
        errors.append(checksum_error)
    restorable = not errors
    validation_status = "invalid"
    if restorable:
        validation_status = "warning" if checksum_status == "missing" else "valid"
    return {
        "backup_path": str(backup_path),
        "filename": backup_path.name,
        "created_at": created_at,
        "backup_kind": backup_kind,
        "size_bytes": _file_size(backup_path),
        "integrity": integrity,
        "checksum_status": checksum_status,
        "checksum_sha256": checksum_sha256,
        "validation_status": validation_status,
        "restorable": restorable,
        "error": "；".join(errors),
        "supported_schema_version": CURRENT_SCHEMA_VERSION,
        **summary,
    }


def _validate_backup(backup_path: Path) -> tuple[bool, str]:
    inspection = _inspect_backup(backup_path)
    return bool(inspection["restorable"]), str(inspection["error"] or "")


def _remove_database_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db_path) + suffix)
        try:
            sidecar.unlink()
        except FileNotFoundError:
            pass


def _quarantine_database(
    db_path: Path,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
    now: datetime,
) -> Path:
    quarantine_dir = policy.backup_dir(project_root) / "quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    quarantine_path = quarantine_dir / (
        f"{db_path.stem}_corrupt_{now.strftime('%Y%m%d_%H%M%S_%f')}" f"{db_path.suffix}"
    )
    os.replace(db_path, quarantine_path)
    for suffix in ("-wal", "-shm"):
        source = Path(str(db_path) + suffix)
        if source.exists():
            os.replace(source, Path(str(quarantine_path) + suffix))
    return quarantine_path


def _copy_backup_into_place(backup_path: Path, db_path: Path) -> None:
    valid, error = _validate_backup(backup_path)
    if not valid:
        raise ValueError(error)
    temp_path = db_path.with_suffix(db_path.suffix + ".restore.tmp")
    try:
        shutil.copy2(backup_path, temp_path)
        if _integrity_for_path(temp_path, quick=False) != "ok":
            raise ValueError("恢复副本完整性检查失败")
        _remove_database_sidecars(db_path)
        os.replace(temp_path, db_path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def prepare_runtime_guard_delivery_database(
    db_path: Path,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """Quarantine a corrupt database and restore the newest valid backup."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    with runtime_guard_delivery_operation_lock(
        db_path,
        timeout_seconds=policy.operation_lock_timeout_seconds,
        poll_seconds=policy.operation_lock_poll_seconds,
    ):
        return _prepare_runtime_guard_delivery_database_locked(
            db_path,
            policy=policy,
            project_root=project_root,
            now=now,
        )


def _prepare_runtime_guard_delivery_database_locked(
    db_path: Path,
    *,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    project_root: str | Path | None,
    now: datetime | None,
) -> dict[str, str]:
    result = {
        "action": "",
        "quarantine_path": "",
        "restored_from": "",
        "recovery_at": "",
        "integrity": "missing" if not db_path.is_file() else "unchecked",
        "error": "",
    }
    if not db_path.is_file() or not policy.integrity_check_on_startup:
        return result
    integrity = _integrity_for_path(db_path, quick=True)
    result["integrity"] = integrity
    if integrity == "ok":
        return result

    generated_at = now or datetime.now()
    quarantine_path = _quarantine_database(
        db_path,
        policy,
        project_root=project_root,
        now=generated_at,
    )
    result["action"] = "quarantined"
    result["quarantine_path"] = str(quarantine_path)
    result["recovery_at"] = _now_text(generated_at)

    if policy.auto_restore_enabled:
        for backup_path in _backup_files(policy.backup_dir(project_root)):
            valid, _error = _validate_backup(backup_path)
            if not valid:
                continue
            _copy_backup_into_place(backup_path, db_path)
            result["action"] = "restored"
            result["restored_from"] = str(backup_path)
            result["integrity"] = "ok"
            break
    if result["action"] == "quarantined":
        result["error"] = "投递库损坏且没有可用备份，已隔离并重建空库"
    return result


def _managed_backup_path(
    backup_path: str | Path,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
) -> Path:
    source = Path(backup_path).resolve()
    backup_dir = policy.backup_dir(project_root).resolve()
    if (
        not source.is_file()
        or source.parent != backup_dir
        or not source.name.startswith("runtime_guard_delivery_")
        or source.suffix.lower() != ".sqlite3"
    ):
        raise ValueError("恢复文件必须来自运行守护投递库备份目录")
    return source


def list_runtime_guard_delivery_backups(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
) -> list[dict[str, Any]]:
    """List managed backups with full integrity, checksum, and schema validation."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    backups: list[dict[str, Any]] = []
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    with policy.repository(db_path).operation_lock():
        for backup_path in _backup_files(policy.backup_dir(project_root)):
            inspection = _inspect_backup(backup_path)
            inspection.pop("delivery_ids", None)
            backups.append(inspection)
    return backups


def preview_runtime_guard_delivery_backup(
    backup_path: str | Path,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """Create a coherent restore preview under the delivery operation gate."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    with policy.repository(db_path).operation_lock():
        return _preview_runtime_guard_delivery_backup_locked(
            backup_path,
            project_root=project_root,
            config=config,
        )


def _preview_runtime_guard_delivery_backup_locked(
    backup_path: str | Path,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """Validate a backup and calculate the exact record impact of restoring it."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    source = _managed_backup_path(
        backup_path,
        policy,
        project_root=project_root,
    )
    backup = _inspect_backup(source, include_ids=True)
    backup_ids = set(backup.pop("delivery_ids", set()))
    backup_state_fingerprint = _delivery_state_fingerprint(
        integrity=str(backup.get("integrity", "") or ""),
        summary=backup,
        delivery_ids=backup_ids,
    )
    backup_file_fingerprint = str(backup.get("checksum_sha256", "") or "")
    if not backup_file_fingerprint:
        backup_file_fingerprint = _sha256(source)
    backup["state_fingerprint"] = backup_state_fingerprint
    backup["file_fingerprint"] = backup_file_fingerprint
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    current_integrity = _integrity_for_path(db_path, quick=True)
    current_error = ""
    current_summary: dict[str, Any] = {
        "schema_version": 0,
        "delivery_count": 0,
        "channel_count": 0,
        "first_completed_at": "",
        "last_completed_at": "",
        "journal_mode": "",
        "delivery_ids": set(),
    }
    if db_path.is_file() and current_integrity == "ok":
        try:
            current_summary = _database_summary(db_path, include_ids=True)
        except (OSError, sqlite3.DatabaseError) as exc:
            current_error = str(exc)
    current_ids = set(current_summary.pop("delivery_ids", set()))
    current_state_fingerprint = _delivery_state_fingerprint(
        integrity=current_integrity,
        summary=current_summary,
        delivery_ids=current_ids,
    )
    retained_ids = current_ids & backup_ids
    removed_ids = current_ids - backup_ids
    restored_ids = backup_ids - current_ids
    warnings: list[str] = []
    if backup["checksum_status"] == "missing":
        warnings.append("备份缺少 SHA-256 校验和，仅通过 SQLite 完整性检查")
    if current_integrity not in {"ok", "missing"}:
        warnings.append("当前投递库已损坏，恢复前会先隔离原文件")
    if removed_ids:
        warnings.append(f"恢复后将移除当前库独有的 {len(removed_ids)} 条投递记录")
    preview_token = _canonical_sha256(
        {
            "backup_path": str(source),
            "backup_file_fingerprint": backup_file_fingerprint,
            "backup_state_fingerprint": backup_state_fingerprint,
            "current_state_fingerprint": current_state_fingerprint,
        }
    )
    return {
        "status": "ready" if backup["restorable"] else "blocked",
        "restorable": bool(backup["restorable"]),
        "requires_confirmation": True,
        "preview_token": preview_token,
        "generated_at": _now_text(),
        "backup": backup,
        "current": {
            "database_path": str(db_path),
            "database_size_bytes": _file_size(db_path),
            "integrity": current_integrity,
            "state_fingerprint": current_state_fingerprint,
            "error": current_error,
            **current_summary,
        },
        "impact": {
            "retained_count": len(retained_ids),
            "removed_count": len(removed_ids),
            "restored_count": len(restored_ids),
            "current_count": len(current_ids),
            "backup_count": len(backup_ids),
        },
        "warnings": warnings,
        "error": str(backup["error"] or ""),
    }


def _create_backup(
    repository: RuntimeGuardDeliveryRepository,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
    now: datetime,
    backup_kind: str = "scheduled",
    protected_paths: set[Path] | None = None,
) -> dict[str, str | int]:
    backup_dir = policy.backup_dir(project_root)
    backup_dir.mkdir(parents=True, exist_ok=True)
    kind_suffix = "" if backup_kind == "scheduled" else f"_{_safe_name(backup_kind, 'safety')}"
    backup_path = backup_dir / (f"runtime_guard_delivery_{now.strftime('%Y%m%d_%H%M%S_%f')}" f"{kind_suffix}.sqlite3")
    temp_path = backup_path.with_suffix(backup_path.suffix + ".tmp")
    checksum_path = _checksum_path(backup_path)
    checksum_temp_path = checksum_path.with_suffix(checksum_path.suffix + ".tmp")
    try:
        repository.backup_to(temp_path)
        integrity = _integrity_for_path(temp_path, quick=False)
        if integrity != "ok":
            raise ValueError(f"在线备份完整性检查失败：{integrity}")
        checksum = _sha256(temp_path)
        checksum_temp_path.write_text(
            f"{checksum}  {backup_path.name}\n",
            encoding="ascii",
        )
        os.replace(temp_path, backup_path)
        try:
            os.replace(checksum_temp_path, checksum_path)
        except OSError:
            backup_path.unlink(missing_ok=True)
            raise
    finally:
        temp_path.unlink(missing_ok=True)
        checksum_temp_path.unlink(missing_ok=True)
        _remove_database_sidecars(temp_path)
        if not backup_path.is_file():
            _remove_database_sidecars(backup_path)

    repository.set_metadata("last_backup_at", _now_text(now))
    repository.set_metadata("last_backup_path", str(backup_path))
    repository.set_metadata("last_backup_sha256", checksum)
    backups = _backup_files(backup_dir)
    protected = {path.resolve() for path in (protected_paths or set())}
    for expired in backups[policy.backup_retention_count :]:
        if expired.resolve() in protected:
            continue
        expired.unlink()
        try:
            _checksum_path(expired).unlink()
        except FileNotFoundError:
            pass
    return {
        "backup_path": str(backup_path),
        "backup_sha256": checksum,
        "backup_size_bytes": _file_size(backup_path),
    }


def _health_snapshot(
    repository: RuntimeGuardDeliveryRepository,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    *,
    project_root: str | Path | None,
    integrity: str,
    actions: list[str] | None = None,
    error: str = "",
) -> dict[str, Any]:
    metadata = repository.metadata()
    statistics = repository.statistics()
    db_path = repository.db_path
    free_bytes = int(statistics["free_pages"]) * int(statistics["page_size"])
    total_bytes = int(statistics["page_count"]) * int(statistics["page_size"])
    status = "healthy" if integrity == "ok" and not error else "error"
    if any(action in {"restored", "quarantined", "manual_restore"} for action in (actions or [])) and not error:
        status = "recovered"
    return {
        "status": status,
        "integrity": integrity,
        "schema_version": int(metadata.get("schema_version", 0) or 0),
        "supported_schema_version": CURRENT_SCHEMA_VERSION,
        "database_path": str(db_path),
        "database_size_bytes": _file_size(db_path),
        "wal_size_bytes": _file_size(Path(str(db_path) + "-wal")),
        "shm_size_bytes": _file_size(Path(str(db_path) + "-shm")),
        "delivery_count": int(statistics["delivery_count"]),
        "channel_count": int(statistics["channel_count"]),
        "journal_mode": str(statistics["journal_mode"]),
        "free_page_bytes": free_bytes,
        "free_page_ratio": (free_bytes / total_bytes if total_bytes else 0.0),
        "last_backup_at": metadata.get("last_backup_at", ""),
        "last_backup_path": metadata.get("last_backup_path", ""),
        "last_backup_sha256": metadata.get("last_backup_sha256", ""),
        "last_checkpoint_at": metadata.get("last_checkpoint_at", ""),
        "last_vacuum_at": metadata.get("last_vacuum_at", ""),
        "last_maintenance_at": metadata.get("last_maintenance_at", ""),
        "last_recovery_action": metadata.get("last_recovery_action", ""),
        "last_recovery_at": metadata.get("last_recovery_at", ""),
        "last_recovery_error": metadata.get("last_recovery_error", ""),
        "quarantine_path": metadata.get("last_quarantine_path", ""),
        "restored_from": metadata.get("last_restored_from", ""),
        "backup_count": len(_backup_files(policy.backup_dir(project_root))),
        "actions": list(actions or []),
        "error": str(error or ""),
    }


def maintain_runtime_guard_delivery_database(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    force_backup: bool = False,
    force_vacuum: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one maintenance cycle under the delivery operation gate."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    repository = policy.repository(db_path)
    try:
        with repository.operation_lock():
            return _maintain_runtime_guard_delivery_database_locked(
                project_root=project_root,
                config=config,
                force_backup=force_backup,
                force_vacuum=force_vacuum,
                now=now,
            )
    except Exception as exc:
        return {
            "status": "error",
            "integrity": "error",
            "schema_version": 0,
            "supported_schema_version": CURRENT_SCHEMA_VERSION,
            "database_path": str(db_path),
            "database_size_bytes": _file_size(db_path),
            "wal_size_bytes": _file_size(Path(str(db_path) + "-wal")),
            "shm_size_bytes": _file_size(Path(str(db_path) + "-shm")),
            "delivery_count": 0,
            "channel_count": 0,
            "backup_count": len(_backup_files(policy.backup_dir(project_root))),
            "actions": [],
            "error": str(exc),
        }


def _maintain_runtime_guard_delivery_database_locked(
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    force_backup: bool = False,
    force_vacuum: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run integrity, checkpoint, online backup, retention, and optional VACUUM."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    generated_at = now or datetime.now()
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    repository = policy.repository(db_path)
    actions: list[str] = []
    try:
        recovery = prepare_runtime_guard_delivery_database(
            db_path,
            project_root=project_root,
            config=config,
            now=generated_at,
        )
        repository.initialize()
        if recovery["action"]:
            repository.set_metadata("last_recovery_action", recovery["action"])
            repository.set_metadata("last_recovery_at", recovery["recovery_at"])
            repository.set_metadata("last_recovery_error", recovery["error"])
            repository.set_metadata(
                "last_quarantine_path",
                recovery["quarantine_path"],
            )
            repository.set_metadata("last_restored_from", recovery["restored_from"])
            actions.append(recovery["action"])

        metadata = repository.metadata()
        if _is_due(
            metadata.get("last_checkpoint_at"),
            policy.checkpoint_interval_minutes,
            generated_at,
        ):
            repository.checkpoint(policy.checkpoint_mode)
            repository.set_metadata("last_checkpoint_at", _now_text(generated_at))
            actions.append("checkpoint")

        metadata = repository.metadata()
        backup_due = policy.auto_backup_enabled and _is_due(
            metadata.get("last_backup_at"),
            policy.backup_interval_minutes,
            generated_at,
        )
        if force_backup or backup_due:
            _create_backup(
                repository,
                policy,
                project_root=project_root,
                now=generated_at,
            )
            actions.append("backup")

        statistics = repository.statistics()
        free_bytes = int(statistics["free_pages"]) * int(statistics["page_size"])
        total_bytes = int(statistics["page_count"]) * int(statistics["page_size"])
        free_ratio = free_bytes / total_bytes if total_bytes else 0.0
        vacuum_due = (
            free_bytes >= policy.vacuum_min_reclaim_mb * 1024.0 * 1024.0 and free_ratio >= policy.vacuum_min_free_ratio
        )
        if force_vacuum or vacuum_due:
            repository.checkpoint("TRUNCATE")
            repository.vacuum()
            repository.set_metadata("last_vacuum_at", _now_text(generated_at))
            actions.append("vacuum")

        integrity = repository.integrity_check(quick=False)
        repository.set_metadata("last_integrity_at", _now_text(generated_at))
        repository.set_metadata("last_integrity_result", integrity)
        repository.set_metadata("last_maintenance_at", _now_text(generated_at))
        error = recovery["error"]
        return _health_snapshot(
            repository,
            policy,
            project_root=project_root,
            integrity=integrity,
            actions=actions,
            error=error,
        )
    except Exception as exc:
        return {
            "status": "error",
            "integrity": "error",
            "schema_version": 0,
            "supported_schema_version": CURRENT_SCHEMA_VERSION,
            "database_path": str(db_path),
            "database_size_bytes": _file_size(db_path),
            "wal_size_bytes": _file_size(Path(str(db_path) + "-wal")),
            "shm_size_bytes": _file_size(Path(str(db_path) + "-shm")),
            "delivery_count": 0,
            "channel_count": 0,
            "backup_count": len(_backup_files(policy.backup_dir(project_root))),
            "actions": actions,
            "error": str(exc),
        }


def _restore_validated_backup_locked(
    source: Path,
    *,
    project_root: str | Path | None,
    config: Any,
    policy: RuntimeGuardDeliveryMaintenancePolicy,
    generated_at: datetime,
) -> dict[str, Any]:
    db_path = runtime_guard_delivery_db_path(project_root, config=config)
    repository = policy.repository(db_path)
    quarantine_path = ""
    safety_backup_path = ""
    safety_backup_sha256 = ""
    if db_path.is_file():
        if _integrity_for_path(db_path, quick=True) == "ok":
            repository.initialize()
            repository.checkpoint("TRUNCATE")
            safety_backup = _create_backup(
                repository,
                policy,
                project_root=project_root,
                now=generated_at,
                backup_kind="safety",
                protected_paths={source},
            )
            safety_backup_path = str(safety_backup["backup_path"])
            safety_backup_sha256 = str(safety_backup["backup_sha256"])
        else:
            quarantine_path = str(
                _quarantine_database(
                    db_path,
                    policy,
                    project_root=project_root,
                    now=generated_at,
                )
            )
    _copy_backup_into_place(source, db_path)
    repository.initialize()
    restored_at = _now_text(generated_at)
    repository.set_metadata("last_recovery_action", "manual_restore")
    repository.set_metadata("last_recovery_at", restored_at)
    repository.set_metadata("last_recovery_error", "")
    repository.set_metadata("last_restored_from", str(source))
    if safety_backup_path:
        repository.set_metadata("last_backup_at", restored_at)
        repository.set_metadata("last_backup_path", safety_backup_path)
        repository.set_metadata("last_backup_sha256", safety_backup_sha256)
        repository.set_metadata("last_safety_backup_path", safety_backup_path)
    if quarantine_path:
        repository.set_metadata("last_quarantine_path", quarantine_path)
    integrity = repository.integrity_check(quick=False)
    result = _health_snapshot(
        repository,
        policy,
        project_root=project_root,
        integrity=integrity,
        actions=["manual_restore"],
    )
    result["safety_backup_path"] = safety_backup_path
    result["quarantine_path"] = quarantine_path
    return result


def restore_runtime_guard_delivery_backup(
    backup_path: str | Path,
    *,
    project_root: str | Path | None = None,
    config: Any = None,
    preview_token: str | None = None,
    operator: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Restore one backup after locking and revalidating its preview fingerprint."""
    policy = RuntimeGuardDeliveryMaintenancePolicy.from_config(config)
    generated_at = now or datetime.now()
    started_at = _now_text(generated_at)
    started_monotonic = time.monotonic()
    operator_text = resolve_ops_operator(operator, fallback="系统操作员")
    provided_token = str(preview_token or "").strip()
    audit: dict[str, Any] = {
        "audit_id": uuid.uuid4().hex,
        "started_at": started_at,
        "completed_at": "",
        "operator": operator_text,
        "status": "failed",
        "backup_path": str(backup_path),
        "backup_filename": Path(str(backup_path)).name,
        "backup_sha256": "",
        "provided_preview_token": provided_token,
        "actual_preview_token": "",
        "before_count": 0,
        "backup_count": 0,
        "after_count": 0,
        "retained_count": 0,
        "removed_count": 0,
        "restored_count": 0,
        "safety_backup_path": "",
        "quarantine_path": "",
        "duration_ms": 0.0,
        "error": "",
    }
    try:
        source = _managed_backup_path(
            backup_path,
            policy,
            project_root=project_root,
        )
        db_path = runtime_guard_delivery_db_path(project_root, config=config)
        repository = policy.repository(db_path)
        with repository.operation_lock():
            locked_preview = preview_runtime_guard_delivery_backup(
                source,
                project_root=project_root,
                config=config,
            )
            actual_token = str(locked_preview.get("preview_token", "") or "")
            backup = dict(locked_preview.get("backup", {}) or {})
            impact = dict(locked_preview.get("impact", {}) or {})
            audit.update(
                {
                    "backup_path": str(source),
                    "backup_filename": source.name,
                    "backup_sha256": str(backup.get("file_fingerprint", "") or ""),
                    "actual_preview_token": actual_token,
                    "before_count": int(impact.get("current_count", 0) or 0),
                    "backup_count": int(impact.get("backup_count", 0) or 0),
                    "retained_count": int(impact.get("retained_count", 0) or 0),
                    "removed_count": int(impact.get("removed_count", 0) or 0),
                    "restored_count": int(impact.get("restored_count", 0) or 0),
                }
            )
            if policy.restore_require_preview_token and not provided_token:
                raise StaleRuntimeGuardDeliveryPreviewError("恢复前必须先生成有效预览")
            if provided_token and not hmac.compare_digest(
                provided_token,
                actual_token,
            ):
                raise StaleRuntimeGuardDeliveryPreviewError("投递库或备份已在预览后变化，请重新预览")
            if not locked_preview.get("restorable"):
                raise ValueError(str(locked_preview.get("error", "") or "备份不可恢复"))
            result = _restore_validated_backup_locked(
                source,
                project_root=project_root,
                config=config,
                policy=policy,
                generated_at=generated_at,
            )
        audit.update(
            {
                "status": "success",
                "after_count": int(result.get("delivery_count", 0) or 0),
                "safety_backup_path": str(result.get("safety_backup_path", "") or ""),
                "quarantine_path": str(result.get("quarantine_path", "") or ""),
            }
        )
        audit["completed_at"] = _now_text(now or datetime.now())
        audit["duration_ms"] = round(
            (time.monotonic() - started_monotonic) * 1000.0,
            3,
        )
        audit_id = _safe_append_recovery_audit(
            audit,
            policy,
            project_root=project_root,
        )
        result["audit_id"] = audit_id
        result["preview_token"] = provided_token
        return result
    except Exception as exc:
        audit["status"] = (
            "blocked"
            if isinstance(
                exc,
                (StaleRuntimeGuardDeliveryPreviewError, TimeoutError, ValueError),
            )
            else "failed"
        )
        audit["error"] = str(exc)
        audit["completed_at"] = _now_text(now or datetime.now())
        audit["duration_ms"] = round(
            (time.monotonic() - started_monotonic) * 1000.0,
            3,
        )
        _safe_append_recovery_audit(
            audit,
            policy,
            project_root=project_root,
        )
        raise


__all__ = [
    "RuntimeGuardDeliveryMaintenancePolicy",
    "StaleRuntimeGuardDeliveryPreviewError",
    "list_runtime_guard_delivery_backups",
    "list_runtime_guard_delivery_recovery_audits",
    "maintain_runtime_guard_delivery_database",
    "prepare_runtime_guard_delivery_database",
    "preview_runtime_guard_delivery_backup",
    "restore_runtime_guard_delivery_backup",
    "runtime_guard_delivery_db_path",
]
