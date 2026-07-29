#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Storage retention manager for NVR clips and audit database references."""

from __future__ import annotations

import logging
from importlib import import_module
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_CFG_CLIP_DIR_KEYS = ("nvr.clip_dir", "gui.defaults.audit_log.clip_dir")
_CFG_DB_PATH_KEYS = ("audit.db_path", "gui.defaults.audit_log.db_path")
_CFG_MAX_DAYS_KEYS = ("retention.max_days", "gui.defaults.audit_log.retention_max_days")
_CFG_MIN_FREE_GB_KEYS = ("retention.min_free_gb", "gui.defaults.audit_log.retention_min_free_gb")
_CFG_INTERVAL_H_KEYS = ("retention.check_interval_h", "gui.defaults.audit_log.retention_check_interval_h")
_CFG_INITIAL_DELAY_KEYS = ("retention.initial_delay_sec",)
_CFG_SHUTDOWN_TIMEOUT_KEYS = ("retention.shutdown_timeout_sec",)
_CFG_SQLITE_TIMEOUT_KEYS = ("retention.sqlite_timeout_sec",)
_CFG_CLEAN_MISSING_KEYS = ("retention.clean_missing_db_references",)
_CFG_STAGING_DIRNAME_KEYS = ("nvr.staging_dirname",)

_SECONDS_PER_DAY = 86400
_BYTES_PER_GB = 1_000_000_000


def _get_mapping_path(data: dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _default_config_value(keys: tuple[str, ...]) -> Any:
    try:
        env_config = import_module("yolov8.utils.common.env_config")
    except Exception as exc:
        logger.debug("DataRetentionManager could not read config defaults: %s", exc, exc_info=True)
        return None

    manager_factory = getattr(env_config, "get_config_manager", None)
    if callable(manager_factory):
        try:
            config = manager_factory()
            getter = getattr(config, "get", None)
            if callable(getter):
                for key in keys:
                    value = getter(key, None)
                    if value not in (None, ""):
                        return value
        except Exception as exc:
            logger.debug(
                "DataRetentionManager could not read active config defaults: %s",
                exc,
                exc_info=True,
            )

    unified_config_manager = getattr(env_config, "ConfigManager", None)
    if unified_config_manager is None:
        return None
    defaults = getattr(unified_config_manager, "_DEFAULT_CONFIG", {})
    if not isinstance(defaults, dict):
        return None
    for key in keys:
        value = _get_mapping_path(defaults, key)
        if value not in (None, ""):
            return value
    return None


@dataclass
class RetentionStats:
    """Snapshot for a retention check."""

    checked_at: float = 0.0
    clip_dir: str = ""
    total_gb: float = 0.0
    used_gb: float = 0.0
    free_gb: float = 0.0
    clip_count: int = 0
    clip_size_gb: float = 0.0
    deleted_files: int = 0
    deleted_gb: float = 0.0
    orphan_records_cleaned: int = 0
    error_msg: str = ""


class DataRetentionManager:
    """Config-driven retention guard for clip files and audit clip references."""

    _instance: "DataRetentionManager | None" = None
    _class_lock = threading.Lock()

    @classmethod
    def instance(cls, cfg: Any = None) -> "DataRetentionManager":
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            elif cfg is not None:
                cls._instance._cfg = cfg
            return cls._instance

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = cfg
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._stats = RetentionStats()
        self._stats_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._callbacks_lock = threading.Lock()
        self._callbacks: list[Callable[[RetentionStats], None]] = []

    def _config(self) -> Any:
        if self._cfg is not None:
            return self._cfg
        try:
            from yolov8.utils.config_manager import ConfigManager

            self._cfg = ConfigManager("config.yaml")
        except Exception as exc:
            logger.debug("DataRetentionManager could not load unified config: %s", exc, exc_info=True)
        return self._cfg

    def _c(self, keys: tuple[str, ...]) -> Any:
        cfg = self._config()
        if cfg is not None:
            getter = getattr(cfg, "get", None)
            if callable(getter):
                for key in keys:
                    try:
                        value = getter(key, default=None)
                    except TypeError:
                        value = getter(key, None)
                    except Exception as exc:
                        logger.debug("Failed to read retention config key %s: %s", key, exc, exc_info=True)
                        continue
                    if value not in (None, ""):
                        return value
        return _default_config_value(keys)

    def _required(self, keys: tuple[str, ...]) -> Any:
        value = self._c(keys)
        if value in (None, ""):
            raise ValueError(f"Missing required retention config value: {keys[0]}")
        return value

    @property
    def clip_dir(self) -> Path:
        path = Path(str(self._required(_CFG_CLIP_DIR_KEYS))).expanduser().resolve()
        forbidden = {
            Path(path.anchor).resolve(),
            Path.cwd().resolve(),
            Path.home().resolve(),
        }
        if path in forbidden:
            raise ValueError(f"Unsafe retention clip directory: {path}")
        return path

    @property
    def db_path(self) -> Path:
        return Path(str(self._required(_CFG_DB_PATH_KEYS))).expanduser().resolve()

    @property
    def max_days(self) -> int:
        value = int(self._required(_CFG_MAX_DAYS_KEYS))
        if value < 1:
            raise ValueError("retention.max_days must be at least one")
        return value

    @property
    def min_free_gb(self) -> float:
        value = float(self._required(_CFG_MIN_FREE_GB_KEYS))
        if value < 0:
            raise ValueError("retention.min_free_gb must not be negative")
        return value

    @property
    def check_interval_sec(self) -> float:
        hours = float(self._required(_CFG_INTERVAL_H_KEYS))
        if hours <= 0:
            raise ValueError("retention.check_interval_h must be greater than zero")
        return max(hours, 1.0 / 60.0) * 3600.0

    @property
    def initial_delay_sec(self) -> float:
        value = float(self._required(_CFG_INITIAL_DELAY_KEYS))
        if value < 0:
            raise ValueError("retention.initial_delay_sec must not be negative")
        return value

    @property
    def shutdown_timeout_sec(self) -> float:
        value = float(self._required(_CFG_SHUTDOWN_TIMEOUT_KEYS))
        if value <= 0:
            raise ValueError("retention.shutdown_timeout_sec must be greater than zero")
        return value

    @property
    def sqlite_timeout_sec(self) -> float:
        value = float(self._required(_CFG_SQLITE_TIMEOUT_KEYS))
        if value <= 0:
            raise ValueError("retention.sqlite_timeout_sec must be greater than zero")
        return value

    @property
    def clean_missing_db_references(self) -> bool:
        value = self._required(_CFG_CLEAN_MISSING_KEYS)
        if not isinstance(value, bool):
            raise ValueError("retention.clean_missing_db_references must be boolean")
        return value

    @property
    def staging_dirname(self) -> str:
        value = str(self._required(_CFG_STAGING_DIRNAME_KEYS)).strip()
        path = Path(value)
        if (
            not value
            or value in {".", ".."}
            or path.is_absolute()
            or len(path.parts) != 1
        ):
            raise ValueError("nvr.staging_dirname must be one relative directory name")
        return value

    def _validate_policy(self) -> None:
        self.clip_dir
        self.db_path
        self.max_days
        self.min_free_gb
        self.check_interval_sec
        self.staging_dirname

    def start(self) -> bool:
        self._validate_policy()
        self.initial_delay_sec
        self.shutdown_timeout_sec
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_evt.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="DataRetentionMgr",
            )
            self._thread.start()
        logger.info(
            "[DataRetention] guard started (max_days=%s, min_free_gb=%s)",
            self.max_days,
            self.min_free_gb,
        )
        return True

    def stop(self) -> bool:
        timeout = self.shutdown_timeout_sec
        with self._lifecycle_lock:
            self._running = False
            self._stop_evt.set()
            thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return True
        thread.join(timeout=timeout)
        if thread.is_alive():
            logger.warning(
                "[DataRetention] guard did not stop within %.2f seconds",
                timeout,
            )
            return False
        with self._lifecycle_lock:
            if self._thread is thread:
                self._thread = None
        logger.info("[DataRetention] guard stopped")
        return True

    def run_now(self) -> RetentionStats:
        stats = self._do_check()
        self._fire_callbacks(stats)
        return stats

    def get_storage_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            stats = self._stats
            return {
                "checked_at": stats.checked_at,
                "clip_dir": stats.clip_dir,
                "total_gb": round(stats.total_gb, 2),
                "used_gb": round(stats.used_gb, 2),
                "free_gb": round(stats.free_gb, 2),
                "clip_count": stats.clip_count,
                "clip_size_gb": round(stats.clip_size_gb, 3),
                "deleted_files": stats.deleted_files,
                "deleted_gb": round(stats.deleted_gb, 3),
                "orphan_records_cleaned": stats.orphan_records_cleaned,
                "error_msg": stats.error_msg,
                "cfg_max_days": self.max_days,
                "cfg_min_free_gb": self.min_free_gb,
            }

    def register_done_callback(self, fn: Callable[[RetentionStats], None]) -> None:
        if not callable(fn):
            raise TypeError("retention callback must be callable")
        with self._callbacks_lock:
            if fn not in self._callbacks:
                self._callbacks.append(fn)

    def _loop(self) -> None:
        try:
            self._stop_evt.wait(self.initial_delay_sec)
            while not self._stop_evt.is_set():
                stats = self._do_check()
                self._fire_callbacks(stats)
                self._stop_evt.wait(self.check_interval_sec)
        finally:
            with self._lifecycle_lock:
                if self._thread is threading.current_thread():
                    self._thread = None
                self._running = False

    def _do_check(self) -> RetentionStats:
        with self._write_lock:
            stats = RetentionStats(checked_at=time.time())
            try:
                self._validate_policy()
                clip_dir = self.clip_dir
                stats.clip_dir = str(clip_dir)
                clip_dir.mkdir(parents=True, exist_ok=True)

                usage = shutil.disk_usage(str(clip_dir))
                stats.total_gb = usage.total / _BYTES_PER_GB
                stats.used_gb = usage.used / _BYTES_PER_GB
                stats.free_gb = usage.free / _BYTES_PER_GB

                clips = self._list_clips_by_age(clip_dir)
                stats.clip_count = len(clips)
                stats.clip_size_gb = sum(self._safe_size(path) for path in clips) / _BYTES_PER_GB

                deleted = self._delete_expired_clips(clips, stats)
                deleted.extend(self._delete_until_free_space_ok(clip_dir, clips, deleted, stats))
                stats.deleted_files = len(deleted)

                if self.db_path.exists() and (
                    deleted or self.clean_missing_db_references
                ):
                    stats.orphan_records_cleaned = self._clean_db_orphans(
                        {path.resolve(strict=False) for path in deleted},
                        clean_missing=self.clean_missing_db_references,
                    )

                logger.info(
                    "[DataRetention] check completed: deleted=%s files (%.3f GB), orphan_records=%s",
                    stats.deleted_files,
                    stats.deleted_gb,
                    stats.orphan_records_cleaned,
                )
            except Exception as exc:
                stats.error_msg = str(exc)
                logger.error("[DataRetention] check failed: %s", exc, exc_info=True)

            with self._stats_lock:
                self._stats = stats
            return stats

    def _list_clips_by_age(self, clip_dir: Path) -> list[Path]:
        def _mtime(path: Path) -> float:
            try:
                return path.stat().st_mtime
            except OSError:
                return float("inf")

        staging_dirname = self.staging_dirname
        clips = (
            path
            for path in clip_dir.rglob("*.mp4")
            if path.is_file()
            and staging_dirname not in path.relative_to(clip_dir).parts
        )
        return sorted(clips, key=_mtime)

    def _delete_expired_clips(self, clips: list[Path], stats: RetentionStats) -> list[Path]:
        now = time.time()
        max_age_sec = self.max_days * _SECONDS_PER_DAY
        deleted: list[Path] = []
        for clip in clips:
            try:
                is_expired = now - clip.stat().st_mtime > max_age_sec
            except OSError:
                continue
            if not is_expired:
                continue
            size = self._safe_unlink(clip)
            if size >= 0:
                stats.deleted_gb += size / _BYTES_PER_GB
                deleted.append(clip)
        return deleted

    def _delete_until_free_space_ok(
        self,
        clip_dir: Path,
        clips: list[Path],
        already_deleted: list[Path],
        stats: RetentionStats,
    ) -> list[Path]:
        threshold_bytes = self.min_free_gb * _BYTES_PER_GB
        deleted_set = {path.resolve() for path in already_deleted if not path.exists()}
        deleted: list[Path] = []
        for clip in clips:
            if not clip.exists() or clip.resolve() in deleted_set:
                continue
            free_bytes = shutil.disk_usage(str(clip_dir)).free
            if free_bytes >= threshold_bytes:
                break
            size = self._safe_unlink(clip)
            if size >= 0:
                stats.deleted_gb += size / _BYTES_PER_GB
                deleted.append(clip)
                logger.info(
                    "[DataRetention] deleted %s to restore free space (free before delete %.1f GB)",
                    clip.name,
                    free_bytes / _BYTES_PER_GB,
                )
        return deleted

    def _safe_size(self, path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def _safe_unlink(self, path: Path) -> int:
        try:
            size = path.stat().st_size
            path.unlink()
            logger.info("[DataRetention] deleted %s (%.1f MB)", path.name, size / 1_000_000)
            return size
        except OSError as exc:
            logger.warning("[DataRetention] failed to delete %s: %s", path.name, exc)
            return -1

    @staticmethod
    def _resolved_reference(value: Any) -> Path | None:
        if value in (None, ""):
            return None
        try:
            return Path(str(value)).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return None

    def _clean_db_orphans(
        self,
        deleted_paths: set[Path | str],
        *,
        clean_missing: bool = False,
    ) -> int:
        normalized_deleted = {
            resolved
            for value in deleted_paths
            if (resolved := self._resolved_reference(value)) is not None
        }
        cleaned = 0
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self.sqlite_timeout_sec,
            )
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("BEGIN IMMEDIATE")
            columns = {
                str(row[1])
                for row in conn.execute("PRAGMA table_info(alert_events)").fetchall()
            }
            rows = conn.execute("SELECT id, clip_path FROM alert_events WHERE clip_path IS NOT NULL").fetchall()
            for row_id, clip_path in rows:
                resolved = self._resolved_reference(clip_path)
                should_clean = resolved in normalized_deleted
                if clean_missing and (resolved is None or not resolved.is_file()):
                    should_clean = True
                if should_clean:
                    if "clip_status" in columns:
                        conn.execute(
                            "UPDATE alert_events "
                            "SET clip_path = NULL, clip_status = 'expired' "
                            "WHERE id = ?",
                            (row_id,),
                        )
                    else:
                        conn.execute(
                            "UPDATE alert_events SET clip_path = NULL WHERE id = ?",
                            (row_id,),
                        )
                    cleaned += 1
            conn.commit()
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            logger.warning("[DataRetention] failed to clean audit DB orphan rows: %s", exc)
        finally:
            if conn is not None:
                conn.close()
        return cleaned

    def _fire_callbacks(self, stats: RetentionStats) -> None:
        with self._callbacks_lock:
            callbacks = tuple(self._callbacks)
        for fn in callbacks:
            try:
                fn(replace(stats))
            except Exception as exc:
                logger.debug("[DataRetention] callback failed: %s", exc, exc_info=True)


__all__ = ["DataRetentionManager", "RetentionStats"]
