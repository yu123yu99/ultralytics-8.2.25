#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated device detection for PP-YOLOE subprocess workflows."""
from __future__ import annotations

import subprocess
import sys

from yolov8.utils.common.process_utils import prepare_subprocess_command


def paddle_cuda_available(
    python_executable: str = sys.executable,
    *,
    timeout_seconds: float,
) -> bool:
    command = prepare_subprocess_command(
        (
            python_executable,
            "-c",
            (
                "import paddle; "
                "raise SystemExit(0 if paddle.is_compiled_with_cuda() "
                "and paddle.device.cuda.device_count() > 0 else 1)"
            ),
        )
    )
    probe = subprocess.run(  # noqa: S603 - executable resolved above
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=float(timeout_seconds),
    )
    return probe.returncode == 0


def resolve_ppyoloe_device(
    requested: str,
    *,
    python_executable: str = sys.executable,
    timeout_seconds: float,
) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized != "auto":
        return str(requested)
    return "0" if paddle_cuda_available(
        python_executable,
        timeout_seconds=timeout_seconds,
    ) else "cpu"


__all__ = ["paddle_cuda_available", "resolve_ppyoloe_device"]
