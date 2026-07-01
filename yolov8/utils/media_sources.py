#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared media-source helpers for GUI and batch workflows."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.data.image_extensions import (
    get_configured_image_extensions,
    iter_image_files as iter_configured_image_files,
)

IMAGE_EXTENSIONS = frozenset(get_configured_image_extensions())
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".ts"})


def source_suffix(source: object) -> str:
    """Return a lower-case suffix for local file-like sources."""
    if isinstance(source, int) or source is None:
        return ""
    text = str(source).strip()
    if not text or text.isdigit():
        return ""
    return Path(text).suffix.lower()


def is_image_source(source: object) -> bool:
    """Return True when source points to a supported still-image file."""
    return source_suffix(source) in get_configured_image_extensions()


def is_video_source(source: object) -> bool:
    """Return True when source points to a supported video file."""
    return source_suffix(source) in VIDEO_EXTENSIONS


def iter_image_files(root: str | Path, *, recursive: bool = True) -> list[Path]:
    """Collect supported image files from a file or directory."""
    return iter_configured_image_files(root, recursive=recursive)


def _relative_parent(input_path: Path, relative_to: str | Path | None) -> Path:
    if relative_to in (None, ""):
        return Path()
    try:
        return input_path.resolve().parent.relative_to(Path(relative_to).resolve())
    except (OSError, ValueError):
        return Path()


def _avoid_existing_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate a unique output path for {path}")


def result_image_path(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    suffix: str = "_pred",
    relative_to: str | Path | None = None,
    preserve_tree: bool = True,
) -> Path:
    """Build a deterministic annotated-image output path."""
    source = Path(input_path)
    relative_parent = _relative_parent(source, relative_to) if preserve_tree else Path()
    output = Path(output_dir) / relative_parent
    safe_suffix = suffix if suffix is not None else "_pred"
    configured_extensions = get_configured_image_extensions()
    extension = source.suffix or (configured_extensions[0] if configured_extensions else "")
    return _avoid_existing_path(output / f"{source.stem}{safe_suffix}{extension}")


__all__ = [
    "IMAGE_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "is_image_source",
    "is_video_source",
    "iter_image_files",
    "result_image_path",
    "source_suffix",
]
