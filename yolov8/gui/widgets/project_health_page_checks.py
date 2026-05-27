#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project health check facade."""
from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.project_health_page_check_models import (
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    ConfigPathIssue,
    HealthCheckResult,
    get_project_root,
    status_to_text,
    summarize_results,
)
from yolov8.gui.widgets.project_health_page_config_checks import (
    _check_config_consistency,
    _check_config_file,
    _check_config_paths,
    _get_nested,
    _load_yaml_file,
    _resolve_config_path,
    _save_yaml_file,
    _set_nested,
    _to_config_path,
    find_missing_config_paths,
    ignore_config_path_issue,
    repair_config_path,
)
from yolov8.gui.widgets.project_health_page_field_checks import (
    _check_configured_stream_sources,
    _check_field_camera,
    _check_field_config,
    _check_field_models,
    _check_field_permissions,
    _check_field_ports,
    _collect_field_ports,
    _is_port_available,
)
from yolov8.gui.widgets.project_health_page_reports import (
    build_diagnostic_report,
    export_diagnostic_report,
)
from yolov8.gui.widgets.project_health_page_runtime_checks import (
    _check_cuda_runtime,
    _check_disk_space,
    _check_model_assets,
    _check_project_root,
    _check_pytest_config,
    _check_python_environment,
    _check_report_writable,
    _check_required_packages,
    _check_requirement_files,
    _check_runtime_dirs,
    _check_runtime_version_alignment,
    _check_text_integrity,
    _iter_text_files,
)
from yolov8.utils.environment_version_guard import collect_runtime_version_status

HealthCheckResult.__module__ = __name__
ConfigPathIssue.__module__ = __name__


def collect_project_health(project_root: Path | None = None) -> list[HealthCheckResult]:
    """Run lightweight project health checks that avoid touching real hardware."""
    root = (project_root or get_project_root()).resolve()
    return [
        _check_project_root(root),
        _check_python_environment(),
        _check_runtime_version_alignment(root),
        _check_config_file(root),
        _check_config_paths(root),
        _check_config_consistency(root),
        _check_pytest_config(root),
        _check_model_assets(root),
        _check_runtime_dirs(root),
        _check_report_writable(root),
        _check_disk_space(root),
        _check_requirement_files(root),
        _check_required_packages(),
        _check_cuda_runtime(),
        _check_text_integrity(root),
    ]


def collect_field_diagnostics(project_root: Path | None = None) -> list[HealthCheckResult]:
    """Run field-oriented diagnostics for deployment readiness."""
    root = (project_root or get_project_root()).resolve()
    return [
        _check_field_camera(),
        _check_configured_stream_sources(root),
        _check_field_models(root),
        _check_cuda_runtime(),
        _check_disk_space(root),
        _check_field_config(root),
        _check_field_ports(root),
        _check_field_permissions(root),
    ]


__all__ = [
    "ConfigPathIssue",
    "HealthCheckResult",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_WARN",
    "build_diagnostic_report",
    "collect_field_diagnostics",
    "collect_project_health",
    "export_diagnostic_report",
    "find_missing_config_paths",
    "get_project_root",
    "ignore_config_path_issue",
    "repair_config_path",
    "status_to_text",
    "summarize_results",
]
