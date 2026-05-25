#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime version checks for project health diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


STATUS_OK = "ok"
STATUS_WARN = "warn"

EXPECTED_ULTRALYTICS_ENV = "YOLOV8_EXPECTED_ULTRALYTICS_VERSION"
EXPECTED_PYTHON_ENV = "YOLOV8_EXPECTED_PYTHON_EXECUTABLE"

ULTRALYTICS_CONFIG_KEYS = (
    "project_health.expected_ultralytics_version",
    "runtime.expected_ultralytics_version",
    "environment.expected_ultralytics_version",
    "version",
)
PYTHON_CONFIG_KEYS = (
    "project_health.expected_python_executable",
    "runtime.python_executable",
    "environment.python_executable",
)


@dataclass(frozen=True)
class ExpectedValue:
    value: str
    source: str


@dataclass(frozen=True)
class RuntimeVersionStatus:
    name: str
    status: str
    detail: str
    suggestion: str = "无需处理"


def collect_runtime_version_status(
    project_root: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    installed_ultralytics_version: str | None = None,
    python_executable: str | Path | None = None,
) -> list[RuntimeVersionStatus]:
    """Collect lightweight runtime version checks for the active interpreter."""
    root = Path(project_root).resolve()
    env = environ if environ is not None else os.environ
    config = _load_config(root)
    checks = [
        _check_python_executable(config, env, python_executable or sys.executable),
        _check_ultralytics_version(root, config, env, installed_ultralytics_version),
    ]
    return checks


def _check_python_executable(
    config: Mapping[str, Any],
    environ: Mapping[str, str],
    current_executable: str | Path,
) -> RuntimeVersionStatus:
    current = str(Path(current_executable).expanduser())
    expected = _expected_from_env_or_config(
        environ=environ,
        env_key=EXPECTED_PYTHON_ENV,
        config=config,
        config_keys=PYTHON_CONFIG_KEYS,
    )
    if expected is None:
        return RuntimeVersionStatus(
            name="python",
            status=STATUS_OK,
            detail=f"Python 解释器：{current}。未配置期望解释器。",
        )

    expected_path = str(Path(expected.value).expanduser())
    if _same_path(current, expected_path):
        return RuntimeVersionStatus(
            name="python",
            status=STATUS_OK,
            detail=f"Python 解释器匹配 {expected.value}（{expected.source}）。",
        )

    return RuntimeVersionStatus(
        name="python",
        status=STATUS_WARN,
        detail=(f"Python 解释器漂移：当前={current}；" f"期望={expected.value}（{expected.source}）。"),
        suggestion=f"请使用 {expected.source} 配置的解释器运行项目。",
    )


def _check_ultralytics_version(
    project_root: Path,
    config: Mapping[str, Any],
    environ: Mapping[str, str],
    installed_version: str | None,
) -> RuntimeVersionStatus:
    expected = _expected_ultralytics_version(project_root, config, environ)
    actual = installed_version if installed_version is not None else _installed_distribution_version("ultralytics")

    if actual is None:
        return RuntimeVersionStatus(
            name="ultralytics",
            status=STATUS_WARN,
            detail="当前环境未安装 ultralytics。",
            suggestion="请在当前项目环境中安装运行依赖。",
        )
    if expected is None:
        return RuntimeVersionStatus(
            name="ultralytics",
            status=STATUS_OK,
            detail=f"已安装 ultralytics={actual}。未配置期望版本。",
        )

    if _normalize_version(actual) == _normalize_version(expected.value):
        return RuntimeVersionStatus(
            name="ultralytics",
            status=STATUS_OK,
            detail=f"ultralytics 版本匹配 {expected.value}（{expected.source}）。",
        )

    return RuntimeVersionStatus(
        name="ultralytics",
        status=STATUS_WARN,
        detail=(f"ultralytics 版本漂移：已安装={actual}；" f"期望={expected.value}（{expected.source}）。"),
        suggestion="请将环境固定到配置的 ultralytics 版本，或在完成兼容性验证后更新项目期望版本。",
    )


def _expected_ultralytics_version(
    project_root: Path,
    config: Mapping[str, Any],
    environ: Mapping[str, str],
) -> ExpectedValue | None:
    configured = _expected_from_env_or_config(
        environ=environ,
        env_key=EXPECTED_ULTRALYTICS_ENV,
        config=config,
        config_keys=ULTRALYTICS_CONFIG_KEYS,
    )
    if configured is not None:
        return configured

    match = re.search(r"ultralytics[-_](\d+(?:\.\d+){1,3}(?:[A-Za-z0-9_.-]*)?)", project_root.name)
    if match:
        return ExpectedValue(match.group(1), f"项目目录名 {project_root.name}")
    return None


def _expected_from_env_or_config(
    *,
    environ: Mapping[str, str],
    env_key: str,
    config: Mapping[str, Any],
    config_keys: tuple[str, ...],
) -> ExpectedValue | None:
    env_value = str(environ.get(env_key, "")).strip()
    if env_value:
        return ExpectedValue(env_value, f"环境变量 {env_key}")

    for key in config_keys:
        value = _get_nested(config, key)
        if value not in (None, ""):
            return ExpectedValue(str(value).strip(), f"配置项 {key}")
    return None


def _load_config(project_root: Path) -> dict[str, Any]:
    config_path = project_root / "config.yaml"
    if not config_path.exists():
        return {}
    try:
        import yaml

        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        pass
    except Exception:
        return None

    try:
        module = importlib.import_module(distribution_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version else None


def _get_nested(data: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = data
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _normalize_version(version: str) -> str:
    value = str(version).strip().lower()
    value = value.removeprefix("ultralytics-").removeprefix("v")
    return value


def _same_path(left: str | Path, right: str | Path) -> bool:
    left_path = Path(left).expanduser()
    right_path = Path(right).expanduser()
    if left_path.exists():
        left_path = left_path.resolve()
    if right_path.exists():
        right_path = right_path.resolve()
    if os.name == "nt":
        return str(left_path).casefold() == str(right_path).casefold()
    return left_path == right_path


__all__ = [
    "EXPECTED_PYTHON_ENV",
    "EXPECTED_ULTRALYTICS_ENV",
    "RuntimeVersionStatus",
    "STATUS_OK",
    "STATUS_WARN",
    "collect_runtime_version_status",
]
