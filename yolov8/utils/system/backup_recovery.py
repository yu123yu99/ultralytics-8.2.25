#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backward-compatible backup recovery facade."""

from __future__ import annotations

from typing import Any, List, Optional

from yolov8.utils.system.backup_manager import BackupInfo, BackupManager


class BackupRecoveryManager(BackupManager):
    """Compatibility wrapper for the legacy backup recovery API."""

    def create_backup(
        self,
        source_paths: List[str],
        backup_name: Optional[str] = None,
        backup_type: str = "full",
        compress: bool = True,
    ) -> BackupInfo:
        return self.create_backup_multi(
            source_paths=source_paths,
            backup_name=backup_name,
            backup_type=backup_type,
            compress=compress,
        )

    def restore_backup(
        self,
        backup_id: str,
        target_dir: Optional[str] = None,
        overwrite: bool = False,
    ) -> bool:
        return self.restore_backup_multi(
            backup_id=backup_id,
            target_dir=target_dir,
            overwrite=overwrite,
        )


def create_backup_recovery_manager(
    backup_dir: str = "backups",
    logger: Optional[Any] = None,
) -> BackupRecoveryManager:
    return BackupRecoveryManager(backup_dir=backup_dir, logger=logger)


__all__ = ["BackupRecoveryManager", "BackupInfo", "create_backup_recovery_manager"]
