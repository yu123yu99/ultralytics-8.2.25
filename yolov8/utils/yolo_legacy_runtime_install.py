#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install and patch helpers for legacy YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import sys
from typing import Any, Callable

from yolov8.utils.common.process_utils import prepare_subprocess_command
from yolov8.utils.common.runtime_paths import resolve_configured_path, to_project_config_path
from yolov8.utils.yolo_legacy_runtime_common import _config_get, _default_install_root, _project_root
from yolov8.utils.yolo_legacy_runtime_constants import (
    LEGACY_YOLO_FAMILIES,
    _CONFIG_KEY_MAP,
    _DISPLAY_NAME_MAP,
    _REPO_URL_MAP,
)
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInstallResult

def _persist_runtime_dir(family: str, runtime_dir: str, config=None, project_root: str | Path | None = None) -> None:
    key = _CONFIG_KEY_MAP[family]
    stored_runtime_dir = to_project_config_path(runtime_dir, project_root=project_root)
    setter = getattr(config, "set", None) if config is not None else None
    saver = getattr(config, "save", None) if config is not None else None
    if callable(setter):
        setter(key, stored_runtime_dir)
        if callable(saver):
            saver()
        return

    root = _project_root(project_root)
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        return
    try:
        import yaml

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        legacy_runtime = data.setdefault("legacy_runtime", {})
        family_cfg = legacy_runtime.setdefault(family, {})
        family_cfg["root"] = stored_runtime_dir
        cfg_path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
    except Exception:
        return


def _resolve_install_target_dir(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    target_dir: str | Path | None = None,
) -> Path:
    if target_dir is not None:
        return Path(target_dir).resolve()
    configured = _config_get(config, _CONFIG_KEY_MAP[family], "").strip()
    if configured:
        return resolve_configured_path(configured, config=config, project_root=project_root).resolve()
    return (_default_install_root(project_root) / family).resolve()


def _patch_yolov9_plots_for_pillow(install_dir: Path) -> bool:
    plots_path = install_dir / "utils" / "plots.py"
    if not plots_path.exists():
        return False
    text = plots_path.read_text(encoding="utf-8")
    if "_font_text_size(" in text:
        return False
    marker = "colors = Colors()  # create instance for 'from utils.plots import colors'\n"
    helper = (
        "colors = Colors()  # create instance for 'from utils.plots import colors'\n\n\n"
        "def _font_text_size(font, text):\n"
        "    if hasattr(font, 'getsize'):\n"
        "        return font.getsize(text)\n"
        "    bbox = font.getbbox(text)\n"
        "    return bbox[2] - bbox[0], bbox[3] - bbox[1]\n"
    )
    updated = text.replace(marker, helper, 1)
    updated = updated.replace("self.font.getsize(label)", "_font_text_size(self.font, label)")
    updated = updated.replace("self.font.getsize(text)", "_font_text_size(self.font, text)")
    if updated == text:
        return False
    plots_path.write_text(updated, encoding="utf-8")
    return True


def _apply_legacy_runtime_compat_patches(family: str, install_dir: Path) -> list[str]:
    notes: list[str] = []
    if family == "yolov9" and _patch_yolov9_plots_for_pillow(install_dir):
        notes.append("已应用 YOLOv9 Pillow 文本绘制兼容补丁。")
    return notes


def _run_capture_command(
    command: list[str],
    *,
    cwd: str | Path,
    on_step: Callable[[str], None] | None = None,
) -> str:
    env = os.environ.copy()
    cwd_text = str(cwd)
    existing_path = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = cwd_text if not existing_path else f"{cwd_text}{os.pathsep}{existing_path}"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if on_step is not None:
        on_step("执行命令: " + " ".join(command))
    arguments = prepare_subprocess_command(command)
    completed = subprocess.run(  # noqa: S603 - executable resolved above
        arguments,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part).strip()
    if completed.returncode != 0:
        raise RuntimeError(output or f"命令执行失败，退出码 {completed.returncode}")
    return output



def install_legacy_runtime(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    target_dir: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    python_executable: str | None = None,
    install_requirements: bool = False,
    discover_runtime: Callable[..., Any] | None = None,
    run_capture_command: Callable[..., str] = _run_capture_command,
    git_which: Callable[[str], str | None] | None = None,
    default_python: str | None = None,
) -> LegacyRuntimeInstallResult:
    family = str(family or "").strip().lower()
    if family not in LEGACY_YOLO_FAMILIES:
        raise ValueError(f"不支持的 legacy 家族：{family}")

    if discover_runtime is None:
        raise ValueError("discover_runtime is required")
    git_which = git_which or shutil.which
    default_python = default_python or sys.executable

    display_name = _DISPLAY_NAME_MAP[family]
    repo_url = _REPO_URL_MAP[family]
    root = _project_root(project_root)
    install_dir = _resolve_install_target_dir(
        family,
        config=config,
        project_root=root,
        target_dir=target_dir,
    )
    install_dir.parent.mkdir(parents=True, exist_ok=True)

    if git_which("git") is None:
        return LegacyRuntimeInstallResult(
            family=family,
            display_name=display_name,
            success=False,
            root_dir=str(install_dir),
            repo_url=repo_url,
            message="未检测到 git，无法自动安装 legacy runtime。",
        )

    command_log: list[str] = []
    try:
        if (install_dir / ".git").exists():
            message = f"{display_name} runtime 已存在，正在执行快速更新..."
            if on_step is not None:
                on_step(message)
            command_log.append(message)
            run_capture_command(["git", "pull", "--ff-only"], cwd=install_dir, on_step=on_step)
        elif install_dir.exists() and any(install_dir.iterdir()):
            raise RuntimeError(f"目标目录非空且不是 git 仓库：{install_dir}")
        else:
            message = f"正在克隆 {display_name} 官方仓库..."
            if on_step is not None:
                on_step(message)
            command_log.append(message)
            run_capture_command(
                ["git", "clone", "--depth", "1", repo_url, str(install_dir)],
                cwd=root,
                on_step=on_step,
            )

        if install_requirements:
            requirements_file = install_dir / "requirements.txt"
            if requirements_file.exists():
                python_cmd = python_executable or default_python
                message = f"正在安装 {display_name} 依赖..."
                if on_step is not None:
                    on_step(message)
                command_log.append(message)
                run_capture_command(
                    [python_cmd, "-m", "pip", "install", "-r", str(requirements_file)],
                    cwd=install_dir,
                    on_step=on_step,
                )

        _persist_runtime_dir(family, str(install_dir), config=config, project_root=root)
        command_log.extend(_apply_legacy_runtime_compat_patches(family, install_dir))
        runtime_info = discover_runtime(family, config=config, project_root=root)
        success = runtime_info.available
        message = (
            f"{display_name} runtime 已安装并写入设置：{install_dir}"
            if success
            else f"{display_name} 仓库已下载，但未识别到可用训练/验证脚本：{install_dir}"
        )
        if on_step is not None:
            on_step(message)
        command_log.append(message)
        return LegacyRuntimeInstallResult(
            family=family,
            display_name=display_name,
            success=success,
            root_dir=str(install_dir),
            repo_url=repo_url,
            message=message,
            command_log=command_log,
            runtime_ready=runtime_info.available,
        )
    except Exception as exc:
        message = f"{display_name} runtime 安装失败：{exc}"
        if on_step is not None:
            on_step(message)
        command_log.append(message)
        return LegacyRuntimeInstallResult(
            family=family,
            display_name=display_name,
            success=False,
            root_dir=str(install_dir),
            repo_url=repo_url,
            message=message,
            command_log=command_log,
            runtime_ready=False,
        )



def install_all_legacy_runtimes(
    *,
    config=None,
    project_root: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    python_executable: str | None = None,
    install_requirements: bool = False,
    install_runtime: Callable[..., LegacyRuntimeInstallResult] | None = None,
) -> list[LegacyRuntimeInstallResult]:
    install_runtime = install_runtime or install_legacy_runtime
    results: list[LegacyRuntimeInstallResult] = []
    for family in LEGACY_YOLO_FAMILIES:
        results.append(
            install_runtime(
                family,
                config=config,
                project_root=project_root,
                on_step=on_step,
                python_executable=python_executable,
                install_requirements=install_requirements,
            )
        )
    return results


__all__ = [
    "_apply_legacy_runtime_compat_patches",
    "_patch_yolov9_plots_for_pillow",
    "_persist_runtime_dir",
    "_resolve_install_target_dir",
    "_run_capture_command",
    "install_all_legacy_runtimes",
    "install_legacy_runtime",
]
