"""Support running the package with ``python -m yolov8``."""

from __future__ import annotations

from yolov8.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
