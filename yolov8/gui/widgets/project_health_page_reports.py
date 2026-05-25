#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report generation for project health diagnostics."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from yolov8.gui.widgets.project_health_page_check_models import (
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    HealthCheckResult,
    get_project_root,
    status_to_text,
    summarize_results,
)

def build_diagnostic_report(
    results: list[HealthCheckResult],
    checked_at: datetime | None = None,
    project_root: Path | None = None,
) -> str:
    """生成可复制/可导出的中文 Markdown 诊断报告。"""
    summary = summarize_results(results)
    checked_text = checked_at.strftime("%Y-%m-%d %H:%M:%S") if checked_at else "-"
    root_text = str((project_root or get_project_root()).resolve())

    lines = [
        "# 项目健康诊断报告",
        "",
        f"- 检测时间：{checked_text}",
        f"- 项目路径：{root_text}",
        f"- 总检查项：{summary['total']}",
        f"- 正常：{summary[STATUS_OK]}",
        f"- 提醒：{summary[STATUS_WARN]}",
        f"- 异常：{summary[STATUS_FAIL]}",
        "",
        "## 检查明细",
        "",
    ]

    for result in results:
        lines.extend(
            [
                f"### {status_to_text(result.status)}：{result.name}",
                "",
                f"- 详情：{result.detail}",
                f"- 建议：{result.suggestion}",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"

def export_diagnostic_report(
    results: list[HealthCheckResult],
    project_root: Path | None = None,
    checked_at: datetime | None = None,
) -> Path:
    """将诊断报告导出到 runs/reports/health 目录。"""
    root = (project_root or get_project_root()).resolve()
    ts = checked_at or datetime.now()
    report_dir = root / "runs" / "reports" / "health"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"project_health_{ts.strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text(
        build_diagnostic_report(results, checked_at=ts, project_root=root),
        encoding="utf-8",
    )
    return report_path

__all__ = ["build_diagnostic_report", "export_diagnostic_report"]
