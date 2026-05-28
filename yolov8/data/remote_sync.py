#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Remote dataset synchronization helpers.

The production path uses Paramiko/SFTP. When Paramiko is unavailable the
engine returns a bounded mock transfer result so GUI callers can still update
progress without hanging.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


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
        self.host = host
        self.port = port
        self.username = username
        self.credential = password_or_key
        self.cfg = cfg
        self.timeout_sec = float(self._cfg_get("remote_sync.timeout_sec", 10))
        self.mock_total_size = int(self._cfg_get("remote_sync.mock_total_size_bytes", 50 * 1024 * 1024))
        self.mock_chunk_size = max(1, int(self._cfg_get("remote_sync.mock_chunk_size_bytes", 1024 * 1024)))
        self.mock_sleep_sec = max(0.0, float(self._cfg_get("remote_sync.mock_sleep_sec", 0.1)))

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
        return os.path.isfile(self.credential)

    @staticmethod
    def _notify_progress(progress_callback, transferred: int, total: int) -> None:
        if not progress_callback:
            return
        try:
            progress_callback(transferred, total)
        except Exception as exc:
            logger.warning("[RemoteSync] Progress callback failed: %s", exc)

    def pull_dataset(self, remote_path: str, local_dir: str, progress_callback=None):
        """Pull a remote file into ``local_dir`` or simulate progress if Paramiko is unavailable."""
        try:
            import paramiko

            has_paramiko = True
        except ImportError:
            paramiko = None
            has_paramiko = False

        local_p = Path(local_dir)
        local_p.mkdir(parents=True, exist_ok=True)

        if not has_paramiko:
            logger.warning("[RemoteSync] Paramiko is unavailable; using mock transfer mode.")
            current = 0
            while current < self.mock_total_size:
                if self.mock_sleep_sec:
                    time.sleep(self.mock_sleep_sec)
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
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        try:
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
            target_stat = sftp.stat(remote_path)
            total_size = target_stat.st_size
            local_save = local_p / os.path.basename(remote_path)

            def sftp_progress(transferred, total):
                self._notify_progress(progress_callback, transferred, total)

            logger.info("[RemoteSync] Downloading %.2f MB from SFTP.", total_size / 1e6)
            sftp.get(remote_path, str(local_save), callback=sftp_progress)

            logger.info("[RemoteSync] Remote sync completed: %s", local_save)
            return {
                "status": "success",
                "msg": f"SFTP sync completed: {local_save}",
                "protocol": "sftp",
            }
        except Exception as exc:
            logger.error("[RemoteSync] SFTP transfer failed: %s", exc)
            raise RuntimeError(f"Remote sync channel failed: {exc}") from exc
        finally:
            if sftp is not None and hasattr(sftp, "close"):
                sftp.close()
            if hasattr(ssh, "close"):
                ssh.close()
