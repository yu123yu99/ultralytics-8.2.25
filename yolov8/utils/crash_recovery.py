#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility layer for legacy crash recovery imports."""

from __future__ import annotations

import atexit
import logging
import os
from dataclasses import dataclass
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

logger = logging.getLogger(__name__)

_CHECKPOINT_PATTERNS = ("last*.pt", "epoch*.pt", "best*.pt")


@dataclass
class CrashRecoveryInfo:
    pid: int | None = None
    is_crashed: bool = False
    last_checkpoint: str = ""
    pid_file: str = ""


class CrashRecoveryManager:
    """Track the training process pid and the most recent checkpoint."""

    def __init__(self, checkpoint_dir: str, training_pid_file: str, logger_obj=None):
        self._checkpoint_dir = Path(checkpoint_dir)
        self._pid_file = Path(training_pid_file)
        self._logger = logger_obj or logger
        self._registered_pid: int | None = None

    def register_training_process(self, pid: int) -> None:
        self._registered_pid = int(pid)
        self._pid_file.parent.mkdir(parents=True, exist_ok=True)
        self._pid_file.write_text(str(self._registered_pid), encoding="utf-8")
        atexit.register(self._cleanup_pid_file)

    def detect_crash(self) -> CrashRecoveryInfo:
        pid = self._read_pid()
        last_checkpoint = self._find_latest_checkpoint()
        pid_file = str(self._pid_file)
        if pid is None:
            return CrashRecoveryInfo(pid=None, is_crashed=False, last_checkpoint=last_checkpoint, pid_file=pid_file)
        if self._is_process_alive(pid):
            return CrashRecoveryInfo(pid=pid, is_crashed=False, last_checkpoint=last_checkpoint, pid_file=pid_file)
        return CrashRecoveryInfo(pid=pid, is_crashed=True, last_checkpoint=last_checkpoint, pid_file=pid_file)

    def _read_pid(self) -> int | None:
        if not self._pid_file.exists():
            return None
        try:
            return int(self._pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _is_process_alive(self, pid: int) -> bool:
        if psutil is None:
            return False
        try:
            return psutil.pid_exists(pid)
        except Exception:
            return False

    def _find_latest_checkpoint(self) -> str:
        if not self._checkpoint_dir.exists():
            return ""
        candidates = []
        for pattern in _CHECKPOINT_PATTERNS:
            candidates.extend(self._checkpoint_dir.rglob(pattern))
        if not candidates:
            return ""
        latest = max(candidates, key=lambda item: item.stat().st_mtime)
        return str(latest)

    def _cleanup_pid_file(self) -> None:
        if self._registered_pid != os.getpid():
            return
        try:
            if self._pid_file.exists():
                self._pid_file.unlink()
        except OSError:
            self._logger.debug("Failed to remove crash recovery pid file: %s", self._pid_file)


def create_crash_recovery_manager(checkpoint_dir: str, training_pid_file: str, logger=None) -> CrashRecoveryManager:
    return CrashRecoveryManager(checkpoint_dir=checkpoint_dir, training_pid_file=training_pid_file, logger_obj=logger)


__all__ = ["CrashRecoveryInfo", "CrashRecoveryManager", "create_crash_recovery_manager"]
