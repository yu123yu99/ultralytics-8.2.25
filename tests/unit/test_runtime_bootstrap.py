#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for project-level runtime bootstrap hooks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
PPYOLOE_ROOT = REPO_ROOT / "ecosystem_runtimes" / "ppyoloe"


def _run_bootstrap_smoke(command: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", command],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_yolov8_bootstrap_unblocks_paddle_then_torch_import_order():
    try:
        import paddle  # noqa: F401
    except Exception:
        return

    completed = _run_bootstrap_smoke(
        "import yolov8; import paddle; import torch; print('YOLOV8_BOOTSTRAP_OK')",
        REPO_ROOT,
    )

    assert completed.returncode == 0, completed.stderr
    assert "YOLOV8_BOOTSTRAP_OK" in completed.stdout


def test_ppdet_bootstrap_unblocks_paddle_then_torch_import_order():
    if not PPYOLOE_ROOT.is_dir():
        pytest.skip("PP-YOLOE runtime is not checked into the repository.")
    try:
        import paddle  # noqa: F401
    except Exception:
        return

    completed = _run_bootstrap_smoke(
        "import ppdet; import paddle; import torch; print('PPDET_BOOTSTRAP_OK')",
        PPYOLOE_ROOT,
    )

    assert completed.returncode == 0, completed.stderr
    assert "PPDET_BOOTSTRAP_OK" in completed.stdout


def test_ext_op_bootstrap_unblocks_paddle_then_torch_import_order():
    if not PPYOLOE_ROOT.is_dir():
        pytest.skip("PP-YOLOE runtime is not checked into the repository.")
    try:
        import paddle  # noqa: F401
    except Exception:
        return

    completed = _run_bootstrap_smoke(
        "import ext_op; import paddle; import torch; print('EXT_OP_BOOTSTRAP_OK')",
        PPYOLOE_ROOT,
    )

    assert completed.returncode == 0, completed.stderr
    assert "EXT_OP_BOOTSTRAP_OK" in completed.stdout
