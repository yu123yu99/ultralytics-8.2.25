#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project health check facade (GUI proxy)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from yolov8.utils.health_check import (
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    ConfigPathIssue,
    HealthCheckResult,
    build_diagnostic_report,
    export_diagnostic_report,
    find_missing_config_paths,
    get_project_root,
    ignore_config_path_issue,
    repair_config_path,
    status_to_text,
    summarize_results,
)

# 导入底层私有检查函数以向后兼容单元测试的 monkeypatch 打补丁操作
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
    _check_text_integrity,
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
    _collect_field_ports,
    _is_port_available,
)
from yolov8.utils.environment_version_guard import collect_runtime_version_status


def _check_field_ports(root: Path) -> HealthCheckResult:
    ports = _collect_field_ports(root)
    port_available = globals().get("_is_port_available", _is_port_available)
    unavailable = [port for port in ports if not port_available(port)]

    if unavailable:
        return HealthCheckResult(
            "端口占用",
            STATUS_WARN,
            f"以下端口可能已被占用：{', '.join(str(port) for port in unavailable)}",
            "请关闭占用端口的程序，或在 config.yaml 中修改 API、RTSP、MQTT 等服务端口后重启 GUI。",
        )

    return HealthCheckResult(
        "端口占用",
        STATUS_OK,
        f"常用服务端口可绑定：{', '.join(str(port) for port in ports)}",
    )


def _check_runtime_version_alignment(root: Path) -> HealthCheckResult:
    # 动态从本模块中获取 collect_runtime_version_status，以完美契合测试的 monkeypatch
    func = globals().get("collect_runtime_version_status", collect_runtime_version_status)
    checks = func(root)
    warnings = [item for item in checks if item.status != STATUS_OK]
    detail = "；".join(item.detail for item in checks)
    suggestion = "；".join(item.suggestion for item in warnings if item.suggestion) or "无需处理"
    status = STATUS_WARN if warnings else STATUS_OK
    return HealthCheckResult("运行时版本", status, detail, suggestion)


def collect_project_health(
    project_root: Path | None = None,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> list[HealthCheckResult]:
    root = (project_root or get_project_root()).resolve()
    checks = (
        ("_check_project_root", _check_project_root, (root,), False),
        ("_check_python_environment", _check_python_environment, (), False),
        (
            "_check_runtime_version_alignment",
            _check_runtime_version_alignment,
            (root,),
            False,
        ),
        ("_check_config_file", _check_config_file, (root,), False),
        ("_check_config_paths", _check_config_paths, (root,), False),
        ("_check_config_consistency", _check_config_consistency, (root,), False),
        ("_check_pytest_config", _check_pytest_config, (root,), False),
        ("_check_model_assets", _check_model_assets, (root,), False),
        ("_check_runtime_dirs", _check_runtime_dirs, (root,), False),
        ("_check_report_writable", _check_report_writable, (root,), False),
        ("_check_disk_space", _check_disk_space, (root,), False),
        ("_check_requirement_files", _check_requirement_files, (root,), False),
        ("_check_required_packages", _check_required_packages, (), False),
        ("_check_cuda_runtime", _check_cuda_runtime, (), False),
        ("_check_text_integrity", _check_text_integrity, (root,), True),
    )
    results: list[HealthCheckResult] = []
    for name, fallback, args, supports_cancellation in checks:
        if stop_requested is not None and stop_requested():
            break
        check = globals().get(name, fallback)
        if supports_cancellation and check is fallback:
            result = check(*args, stop_requested=stop_requested)
        else:
            result = check(*args)
        results.append(result)
    return results


def collect_field_diagnostics(project_root: Path | None = None) -> list[HealthCheckResult]:
    root = (project_root or get_project_root()).resolve()
    return [
        globals().get("_check_field_camera", _check_field_camera)(),
        globals().get("_check_configured_stream_sources", _check_configured_stream_sources)(root),
        globals().get("_check_field_models", _check_field_models)(root),
        globals().get("_check_cuda_runtime", _check_cuda_runtime)(),
        globals().get("_check_disk_space", _check_disk_space)(root),
        globals().get("_check_field_config", _check_field_config)(root),
        globals().get("_check_field_ports", _check_field_ports)(root),
        globals().get("_check_field_permissions", _check_field_permissions)(root),
    ]


# 兼容性重定义模块名
HealthCheckResult.__module__ = __name__
ConfigPathIssue.__module__ = __name__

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
    "collect_runtime_version_status",
]
