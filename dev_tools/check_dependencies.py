#!/usr/bin/env python3
"""Backward-compatible dependency-only project doctor entrypoint."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolov8.cli import main as cli_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Validate Python, core dependencies, and PySide GUI dependencies."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["doctor", "--dependencies-only", *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
