"""Standard-stream helpers for UTF-8 subprocess protocols."""

from __future__ import annotations

import sys
from typing import TextIO


def configure_utf8_standard_streams(
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Configure text streams used by subprocess consumers to emit UTF-8."""
    for stream in (stdout or sys.stdout, stderr or sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


__all__ = ["configure_utf8_standard_streams"]
