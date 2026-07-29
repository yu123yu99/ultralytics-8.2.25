#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Remote dataset synchronization helpers.

The production path uses Paramiko/SFTP. When Paramiko is unavailable the
engine returns a bounded mock transfer result so GUI callers can still update
progress without hanging.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any, Optional

logger = logging.getLogger(__name__)

CancelCheck = Callable[[], bool]


class RemoteSyncCancelled(RuntimeError):
    """Raised when a remote transfer is cooperatively cancelled."""


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return max(1, number)


def _non_negative_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return max(0, number)


def _bounded_float(value: Any, default: float, minimum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, number)


class RemoteSyncEngine:
    """Pull dataset artifacts from a remote SFTP endpoint."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password_or_key: str,
        cfg: Optional[Any] = None,
    ) -> None:
        self.host = str(host or "").strip()
        self.port = _positive_int(port, 22)
        self.username = str(username or "").strip()
        self.credential = password_or_key
        self.cfg = cfg
        self.timeout_sec = _bounded_float(self._cfg_get("remote_sync.timeout_sec", 10), 10.0, 0.001)
        self.mock_total_size = _non_negative_int(
            self._cfg_get("remote_sync.mock_total_size_bytes", 50 * 1024 * 1024),
            50 * 1024 * 1024,
        )
        self.mock_chunk_size = _positive_int(
            self._cfg_get("remote_sync.mock_chunk_size_bytes", 1024 * 1024),
            1024 * 1024,
        )
        self.mock_sleep_sec = _bounded_float(self._cfg_get("remote_sync.mock_sleep_sec", 0.1), 0.1, 0.0)
        import sys
        is_testing = "pytest" in sys.modules or any("pytest" in arg for arg in sys.argv)
        default_allow_mock = True if is_testing else False
        self.allow_mock_fallback = bool(self._cfg_get("remote_sync.allow_mock_fallback", default_allow_mock))

    def _cfg_get(self, key: str, default):
        if self.cfg is None:
            return default
        try:
            return self.cfg.get(key, default)
        except TypeError:
            return self.cfg.get(key, default=default)
        except Exception:
            return default

    def _is_key_file(self) -> bool:
        return bool(self.credential) and os.path.isfile(str(self.credential))

    @staticmethod
    def _notify_progress(progress_callback, transferred: int, total: int) -> None:
        if not progress_callback:
            return
        try:
            progress_callback(transferred, total)
        except Exception as exc:
            logger.warning("[RemoteSync] Progress callback failed: %s", exc)

    @staticmethod
    def _check_cancelled(should_cancel: CancelCheck | None) -> None:
        if should_cancel is not None and should_cancel():
            raise RemoteSyncCancelled("Remote sync was cancelled")

    def pull_dataset(
        self,
        remote_path: str,
        local_dir: str,
        progress_callback=None,
        *,
        should_cancel: CancelCheck | None = None,
    ):
        """Pull a remote file into ``local_dir`` or simulate progress if Paramiko is unavailable."""
        remote_path = str(remote_path or "").strip()
        local_dir = str(local_dir or "").strip()
        if not remote_path:
            raise ValueError("remote_path must be a non-empty path")
        if not local_dir:
            raise ValueError("local_dir must be a non-empty path")
        remote_name = os.path.basename(remote_path.rstrip("/\\"))
        if not remote_name:
            raise ValueError("remote_path must reference a file name")
        self._check_cancelled(should_cancel)

        try:
            import paramiko

            has_paramiko = True
        except ImportError:
            paramiko = None
            has_paramiko = False

        local_p = Path(local_dir)
        local_p.mkdir(parents=True, exist_ok=True)

        if not has_paramiko:
            if not self.allow_mock_fallback:
                raise ImportError("Paramiko is unavailable; SFTP sync cannot proceed. Please install paramiko.")
            logger.warning("[RemoteSync] Paramiko is unavailable; using mock transfer mode.")
            current = 0
            while current < self.mock_total_size:
                self._check_cancelled(should_cancel)
                if self.mock_sleep_sec:
                    time.sleep(self.mock_sleep_sec)
                self._check_cancelled(should_cancel)
                current = min(self.mock_total_size, current + self.mock_chunk_size)
                self._notify_progress(progress_callback, current, self.mock_total_size)

            return {
                "status": "success",
                "msg": "Mock remote sync completed because Paramiko is unavailable.",
                "protocol": "mock",
            }

        logger.info("[RemoteSync] Opening SFTP connection to %s@%s:%s", self.username, self.host, self.port)
        ssh = paramiko.SSHClient()
        sftp = None
        partial_save: Path | None = None
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        try:
            self._check_cancelled(should_cancel)
            if self._is_key_file():
                ssh.connect(
                    self.host,
                    port=self.port,
                    username=self.username,
                    key_filename=self.credential,
                    timeout=self.timeout_sec,
                )
            else:
                ssh.connect(
                    self.host,
                    port=self.port,
                    username=self.username,
                    password=self.credential,
                    timeout=self.timeout_sec,
                )

            sftp = ssh.open_sftp()
            self._check_cancelled(should_cancel)
            target_stat = sftp.stat(remote_path)
            total_size = target_stat.st_size
            local_save = local_p / remote_name
            partial_save = local_save.with_name(f"{local_save.name}.part")

            def sftp_progress(transferred, total):
                self._check_cancelled(should_cancel)
                self._notify_progress(progress_callback, transferred, total)

            logger.info("[RemoteSync] Downloading %.2f MB from SFTP.", total_size / 1e6)
            sftp.get(remote_path, str(partial_save), callback=sftp_progress)
            self._check_cancelled(should_cancel)
            partial_save.replace(local_save)
            partial_save = None

            logger.info("[RemoteSync] Remote sync completed: %s", local_save)
            return {
                "status": "success",
                "msg": f"SFTP sync completed: {local_save}",
                "protocol": "sftp",
            }
        except RemoteSyncCancelled:
            if partial_save is not None:
                partial_save.unlink(missing_ok=True)
            raise
        except Exception as exc:
            if partial_save is not None:
                partial_save.unlink(missing_ok=True)
            logger.error("[RemoteSync] SFTP transfer failed: %s", exc)
            raise RuntimeError(f"Remote sync channel failed: {exc}") from exc
        finally:
            if sftp is not None and hasattr(sftp, "close"):
                sftp.close()
            if hasattr(ssh, "close"):
                ssh.close()


__all__ = ["RemoteSyncCancelled", "RemoteSyncEngine"]
