"""Shared filesystem helpers for YOLO annotation validators."""

from __future__ import annotations

import os
import uuid
from pathlib import Path


def normalize_labels_directory(labels_dir: str | Path) -> Path:
    value = str(labels_dir).strip()
    if not value:
        raise ValueError("labels_dir must not be empty")
    return Path(value).expanduser()


def collect_label_files(labels_dir: Path) -> tuple[list[Path], list[str]]:
    if not labels_dir.exists():
        return [], [f"标签目录不存在: {labels_dir}"]
    if not labels_dir.is_dir():
        return [], [f"标签路径不是目录: {labels_dir}"]
    try:
        files = sorted(
            path
            for path in labels_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".txt"
        )
    except OSError as exc:
        return [], [f"扫描标签目录失败: {exc}"]
    return files, []


def atomic_write_lines(path: Path, lines: list[str]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "atomic_write_lines",
    "collect_label_files",
    "normalize_labels_directory",
]
