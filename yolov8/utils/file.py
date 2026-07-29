"""Compatibility exports for the relocated file utility module."""

from yolov8.utils.common.file import (
    atomic_write,
    backup_file,
    batch_backup_files,
    calculate_file_hash,
    ensure_dir_exists,
    ensure_file_exists,
    get_statistics,
    reset_statistics,
    safe_copy_file,
    safe_json_load,
    safe_json_save,
    validate_file_integrity,
    validate_model_path,
)

__all__ = [
    "safe_json_load",
    "safe_json_save",
    "calculate_file_hash",
    "ensure_file_exists",
    "ensure_dir_exists",
    "validate_model_path",
    "backup_file",
    "batch_backup_files",
    "safe_copy_file",
    "atomic_write",
    "get_statistics",
    "reset_statistics",
    "validate_file_integrity",
]
