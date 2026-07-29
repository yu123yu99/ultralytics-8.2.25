#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Environment and neutral-directory probes for PP-YOLOE runtimes."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Callable

from yolov8.utils.common.runtime_paths import resolve_configured_path
from yolov8.utils.ppyoloe_runtime_models import (
    PPYOLOEPrepareSettings,
    PPYOLOERuntimeState,
    PPYOLOERuntimeStatus,
    load_ppyoloe_prepare_settings,
)
from yolov8.utils.ppyoloe_runtime_process import PPYOLOECommandRunner, PPYOLOEPreparationCancelled


_JSON_MARKER = "__PPYOLOE_RUNTIME_JSON__="
_SOURCE_MARKERS = ("setup.py", "ppdet/__init__.py", "tools/train.py", "tools/eval.py")


def _project_root(project_root: str | Path | None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def resolve_ppyoloe_runtime_root(config=None, project_root: str | Path | None = None) -> Path:
    root = _project_root(project_root)
    configured = str(config.get("ecosystem_runtime.ppyoloe.root", "") or "").strip() if config else ""
    if configured:
        return resolve_configured_path(configured, config=config, project_root=root).resolve()
    return (root / "ecosystem_runtimes" / "ppyoloe").resolve()


def _source_available(root: Path) -> bool:
    return root.is_dir() and all((root / marker).exists() for marker in _SOURCE_MARKERS)


def _new_runner(settings: PPYOLOEPrepareSettings) -> PPYOLOECommandRunner:
    return PPYOLOECommandRunner(
        poll_interval_seconds=settings.poll_interval_seconds,
        terminate_timeout_seconds=settings.terminate_timeout_seconds,
    )


def _parse_json_marker(output: str) -> dict:
    for line in reversed(str(output or "").splitlines()):
        if line.startswith(_JSON_MARKER):
            payload = json.loads(line[len(_JSON_MARKER) :])
            return payload if isinstance(payload, dict) else {"value": payload}
    raise ValueError("PP-YOLOE 子进程未返回结构化结果")


def _missing_modules(
    settings: PPYOLOEPrepareSettings,
    runner: PPYOLOECommandRunner,
    *,
    cwd: Path,
    is_cancelled: Callable[[], bool] | None,
) -> tuple[str, ...]:
    script = (
        "import importlib.util,json,sys;"
        "missing=[name for name in sys.argv[1:] if importlib.util.find_spec(name) is None];"
        f"print('{_JSON_MARKER}'+json.dumps({{'missing':missing}}))"
    )
    modules = [item.module for item in settings.required_packages]
    result = runner.run(
        [settings.python_executable, "-c", script, *modules],
        cwd=cwd,
        timeout_seconds=settings.probe_timeout_seconds,
        is_cancelled=is_cancelled,
    )
    return tuple(str(item) for item in _parse_json_marker(result.output).get("missing", []))


def _site_packages_dir(
    settings: PPYOLOEPrepareSettings,
    runner: PPYOLOECommandRunner,
    *,
    cwd: Path,
    is_cancelled: Callable[[], bool] | None,
) -> Path:
    script = (
        "import json,sysconfig;"
        f"print('{_JSON_MARKER}'+json.dumps({{'purelib':sysconfig.get_path('purelib')}}))"
    )
    result = runner.run(
        [settings.python_executable, "-c", script],
        cwd=cwd,
        timeout_seconds=settings.probe_timeout_seconds,
        is_cancelled=is_cancelled,
    )
    purelib = str(_parse_json_marker(result.output).get("purelib", "")).strip()
    if not purelib:
        raise RuntimeError("无法解析 PP-YOLOE 目标解释器的 site-packages 目录")
    return Path(purelib).resolve()


def _registration_matches(path: Path, root: Path) -> bool:
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        candidate = line.strip()
        if not candidate or candidate.startswith("import "):
            continue
        try:
            if Path(candidate).resolve() == root.resolve():
                return True
        except OSError:
            continue
    return False


def _probe_runtime(
    root: Path,
    settings: PPYOLOEPrepareSettings,
    runner: PPYOLOECommandRunner,
    *,
    is_cancelled: Callable[[], bool] | None,
) -> tuple[bool, dict, str]:
    script = f'''import json, os, traceback
payload = {{"ok": False}}
expected_root = os.path.realpath(__import__("sys").argv[1])
try:
    import ppdet
    import ext_op
    import paddle
    import torch
    ppdet_file = os.path.realpath(ppdet.__file__)
    ext_op_file = os.path.realpath(ext_op.__file__)
    payload.update({{
        "ok": os.path.commonpath([expected_root, ppdet_file]) == expected_root and os.path.commonpath([expected_root, ext_op_file]) == expected_root,
        "ppdet_file": ppdet_file,
        "ext_op_file": ext_op_file,
        "paddle_version": str(getattr(paddle, "__version__", "")),
        "paddledet_version": str(getattr(ppdet, "__version__", "")),
        "paddledet_commit": str(getattr(ppdet, "__git_commit__", "")),
    }})
    if not payload["ok"]:
        payload["error"] = "导入到的 ppdet/ext_op 不属于配置的 PaddleDetection 根目录"
except BaseException as exc:
    payload["error"] = f"{{type(exc).__name__}}: {{exc}}"
    payload["traceback"] = traceback.format_exc()
print("{_JSON_MARKER}" + json.dumps(payload, ensure_ascii=False))
raise SystemExit(0 if payload["ok"] else 1)
'''
    with tempfile.TemporaryDirectory(prefix="ppyoloe-neutral-probe-") as neutral_cwd:
        result = runner.run(
            [settings.python_executable, "-c", script, str(root)],
            cwd=neutral_cwd,
            timeout_seconds=settings.probe_timeout_seconds,
            is_cancelled=is_cancelled,
            check=False,
        )
    try:
        payload = _parse_json_marker(result.output)
    except (ValueError, json.JSONDecodeError):
        return False, {}, result.output
    return bool(result.returncode == 0 and payload.get("ok")), payload, result.output


def _source_metadata(
    root: Path,
    settings: PPYOLOEPrepareSettings,
    runner: PPYOLOECommandRunner,
    *,
    is_cancelled: Callable[[], bool] | None,
) -> tuple[str, str]:
    version = ""
    setup_path = root / "setup.py"
    if setup_path.is_file():
        match = re.search(
            r"^PPDET_VERSION\s*=\s*['\"]([^'\"]+)['\"]",
            setup_path.read_text(encoding="utf-8", errors="replace"),
            re.MULTILINE,
        )
        if match:
            version = match.group(1)
    commit = ""
    git_executable = shutil.which("git")
    if git_executable and (root / ".git").exists():
        result = runner.run(
            [git_executable, "-C", str(root), "rev-parse", "HEAD"],
            cwd=root,
            timeout_seconds=settings.probe_timeout_seconds,
            is_cancelled=is_cancelled,
            check=False,
        )
        if result.returncode == 0:
            commit = result.output.strip().splitlines()[-1]
    return version, commit


def inspect_ppyoloe_runtime(
    *,
    config=None,
    project_root: str | Path | None = None,
    root_override: str | Path | None = None,
    settings: PPYOLOEPrepareSettings | None = None,
    runner: PPYOLOECommandRunner | None = None,
    run_probe: bool = True,
    is_cancelled: Callable[[], bool] | None = None,
) -> PPYOLOERuntimeStatus:
    settings = settings or load_ppyoloe_prepare_settings(config)
    runner = runner or _new_runner(settings)
    root = Path(root_override).resolve() if root_override else resolve_ppyoloe_runtime_root(config, project_root)
    if not _source_available(root):
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.ABSENT,
            str(root),
            "未找到完整的 PaddleDetection 源码（需要 setup.py、ppdet 与训练/验证入口）。",
        )
    try:
        missing = _missing_modules(settings, runner, cwd=root, is_cancelled=is_cancelled)
        site_packages = _site_packages_dir(settings, runner, cwd=root, is_cancelled=is_cancelled)
    except PPYOLOEPreparationCancelled:
        raise
    except Exception as exc:
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.IMPORT_FAILED,
            str(root),
            f"运行时环境探测失败：{exc}",
            source_available=True,
            probe_output=str(exc),
        )
    registered = _registration_matches(site_packages / settings.registration_filename, root)
    if missing:
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.DEPENDENCIES_MISSING,
            str(root),
            f"PaddleDetection 源码可用，但缺少依赖模块：{', '.join(missing)}。",
            source_available=True,
            registered=registered,
            missing_modules=missing,
        )
    if not registered:
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.SOURCE_ONLY,
            str(root),
            "PaddleDetection 源码与基础依赖已找到，但尚未注册到当前解释器。",
            source_available=True,
        )
    if not run_probe:
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.REGISTERED,
            str(root),
            "PaddleDetection 已注册到当前解释器，等待中立目录导入验证。",
            source_available=True,
            registered=True,
        )
    ok, payload, output = _probe_runtime(root, settings, runner, is_cancelled=is_cancelled)
    if not ok:
        reason = str(payload.get("error", "") or "中立目录导入探针失败")
        return PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.IMPORT_FAILED,
            str(root),
            f"PP-YOLOE 已注册，但导入验证失败：{reason}",
            source_available=True,
            registered=True,
            probe_output=output,
        )
    source_version, source_commit = _source_metadata(root, settings, runner, is_cancelled=is_cancelled)
    payload_commit = str(payload.get("paddledet_commit", ""))
    return PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.READY,
        str(root),
        "PP-YOLOE 已通过 ppdet、ext_op、Paddle 与 Torch 中立目录导入验证。",
        source_available=True,
        registered=True,
        paddle_version=str(payload.get("paddle_version", "")),
        paddledet_version=str(payload.get("paddledet_version", "") or source_version),
        paddledet_commit=source_commit if payload_commit in {"", "Unknown"} else payload_commit,
        probe_output=output,
    )


__all__ = ["inspect_ppyoloe_runtime", "resolve_ppyoloe_runtime_root"]
