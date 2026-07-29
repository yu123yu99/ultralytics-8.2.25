#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Python interpreter helpers for isolated external YOLO runtimes."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from yolov8.utils.yolo_ecosystem_runtime_results import EcosystemRuntimeInfo


def runtime_python_executable(runtime: EcosystemRuntimeInfo) -> str:
    """Return the interpreter assigned to a runtime, or the current interpreter."""
    configured = str(runtime.python_executable or "").strip()
    return configured or sys.executable


def probe_python_module(
    python_executable: str,
    module_name: str,
    *,
    timeout_sec: float | None,
) -> tuple[bool, str]:
    """Check whether a module can be resolved by a specific Python interpreter."""
    executable = str(python_executable or "").strip()
    if not executable:
        return False, "未配置 Python 解释器。"

    resolved = shutil.which(executable)
    if resolved:
        executable = str(Path(resolved).resolve())
    else:
        path = Path(executable).expanduser()
        if not path.exists() or not path.is_file():
            return False, f"Python 解释器不存在：{executable}"
        executable = str(path.resolve())

    try:
        if Path(executable).resolve() == Path(sys.executable).resolve():
            available = find_spec(module_name) is not None
            return available, "" if available else f"当前 Python 未安装 {module_name}。"
    except OSError:
        pass

    probe_code = (
        "import importlib.util, sys; "
        "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) is not None else 1)"
    )
    try:
        completed = subprocess.run(
            [executable, "-c", probe_code, module_name],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"无法探测 Python 解释器 {executable}：{exc}"
    if completed.returncode == 0:
        return True, ""
    details = (completed.stderr or completed.stdout or "").strip()
    suffix = f"：{details}" if details else ""
    return False, f"Python 解释器 {executable} 未安装 {module_name}{suffix}"


__all__ = [
    "probe_python_module",
    "runtime_python_executable",
]
