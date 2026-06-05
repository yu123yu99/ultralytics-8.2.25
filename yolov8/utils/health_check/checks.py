#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project health check facade."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.health_check.check_models import (
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    HealthCheckResult,
    get_project_root,
    status_to_text,
    summarize_results,
)
from yolov8.utils.health_check.config_checks import (
    _check_config_consistency,
    _check_config_file,
    _check_config_paths,
)
from yolov8.utils.health_check.field_checks import (
    _check_configured_stream_sources,
    _check_field_camera,
    _check_field_config,
    _check_field_models,
    _check_field_permissions,
    _check_field_ports,
)
from yolov8.utils.health_check.runtime_checks import (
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
)

def collect_project_health(project_root: Path | None = None) -> list[HealthCheckResult]:
    """运行轻量级的项目健康检查（避免触及真实硬件）。"""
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
    """运行面向现场部署的硬件和连通性诊断。"""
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
    "collect_project_health",
    "collect_field_diagnostics",
]
