#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Facade wrappers for legacy YOLO runtime installation."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

from yolov8.utils.yolo_legacy_runtime_install import (
    install_all_legacy_runtimes as _install_all_legacy_runtimes_impl,
    install_legacy_runtime as _install_legacy_runtime_impl,
)
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInstallResult


def _facade():
    return sys.modules["yolov8.utils.yolo_legacy_runtime"]


def install_legacy_runtime(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    target_dir: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    python_executable: str | None = None,
    install_requirements: bool = False,
) -> LegacyRuntimeInstallResult:
    return _install_legacy_runtime_impl(
        family,
        config=config,
        project_root=project_root,
        target_dir=target_dir,
        on_step=on_step,
        python_executable=python_executable,
        install_requirements=install_requirements,
        discover_runtime=_facade().discover_legacy_runtime,
        run_capture_command=_facade()._run_capture_command,
        git_which=_facade().shutil.which,
        default_python=_facade().sys.executable,
    )


def install_all_legacy_runtimes(
    *,
    config=None,
    project_root: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    python_executable: str | None = None,
    install_requirements: bool = False,
) -> list[LegacyRuntimeInstallResult]:
    return _install_all_legacy_runtimes_impl(
        config=config,
        project_root=project_root,
        on_step=on_step,
        python_executable=python_executable,
        install_requirements=install_requirements,
        install_runtime=_facade().install_legacy_runtime,
    )
