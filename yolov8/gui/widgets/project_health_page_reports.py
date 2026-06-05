#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report generation for project health diagnostics (GUI proxy)."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path
    from yolov8.gui.widgets.project_health_page_check_models import HealthCheckResult

from yolov8.utils.health_check.reports import (
    build_diagnostic_report as _build,
    export_diagnostic_report as _export,
)

def build_diagnostic_report(
    results: list[HealthCheckResult],
    checked_at: datetime | None = None,
    project_root: Path | None = None,
) -> str:
    """生成可复制/可导出的中文 Markdown 诊断报告（代理至底层）。"""
    return _build(results, checked_at=checked_at, project_root=project_root)

def export_diagnostic_report(
    results: list[HealthCheckResult],
    project_root: Path | None = None,
    checked_at: datetime | None = None,
) -> Path:
    """将诊断报告导出（代理至底层）。"""
    return _export(results, project_root=project_root, checked_at=checked_at)

__all__ = ["build_diagnostic_report", "export_diagnostic_report"]
