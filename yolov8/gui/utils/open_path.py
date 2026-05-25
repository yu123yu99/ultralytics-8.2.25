#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for opening files or directories from the GUI."""
from __future__ import annotations

import subprocess
import sys
from os import PathLike
from pathlib import Path

PathInput = str | PathLike[str]


def _directory_target(path: Path) -> Path:
    return path if path.is_dir() else path.parent


def build_open_path_command(path_like: PathInput, *, select: bool = False) -> list[str]:
    """Build a platform-specific command without invoking a shell."""
    path = Path(path_like).expanduser()

    if sys.platform.startswith("win"):
        if select and path.is_file():
            return ["explorer", f"/select,{path}"]
        return ["explorer", str(_directory_target(path))]

    if sys.platform == "darwin":
        if select and path.exists():
            return ["open", "-R", str(path)]
        return ["open", str(_directory_target(path))]

    return ["xdg-open", str(_directory_target(path))]


def open_path(path_like: PathInput, *, select: bool = False) -> subprocess.Popen:
    """Open a file's parent directory or select it in the platform file manager."""
    return subprocess.Popen(build_open_path_command(path_like, select=select))


__all__ = ["build_open_path_command", "open_path"]
