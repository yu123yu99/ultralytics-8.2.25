#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cancellable and transactional preparation of a PP-YOLOE runtime."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Callable
from uuid import uuid4

from yolov8.utils.common.runtime_paths import resolve_configured_path
from yolov8.utils.ppyoloe_runtime_compat import RuntimeFileTransaction, apply_ppyoloe_runtime_compatibility
from yolov8.utils.ppyoloe_runtime_models import (
    PPYOLOEPrepareResult,
    PPYOLOEPrepareSettings,
    PPYOLOERuntimeState,
    PPYOLOERuntimeStatus,
    load_ppyoloe_prepare_settings,
)
from yolov8.utils.ppyoloe_runtime_probe import (
    _missing_modules,
    _new_runner,
    _project_root,
    _registration_matches,
    _site_packages_dir,
    _source_available,
    inspect_ppyoloe_runtime,
    resolve_ppyoloe_runtime_root,
)
from yolov8.utils.ppyoloe_runtime_process import PPYOLOECommandRunner, PPYOLOEPreparationCancelled
from yolov8.utils.yolo_ecosystem_runtime_install_helpers import _persist_runtime_dir


def _runtime_root_is_already_configured(config, root: Path, project_root: str | Path | None) -> bool:
    if config is None:
        return False
    configured = str(config.get("ecosystem_runtime.ppyoloe.root", "") or "").strip()
    if not configured:
        return False
    resolved = resolve_configured_path(configured, config=config, project_root=_project_root(project_root))
    return resolved.resolve() == root.resolve()


def _safe_remove_controlled_path(path: Path, parent: Path) -> None:
    resolved = path.resolve()
    if resolved.parent != parent.resolve() or not resolved.name.startswith(".ppyoloe.prepare-"):
        raise RuntimeError(f"拒绝清理非受控 PP-YOLOE 临时目录：{resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def prepare_ppyoloe_runtime(
    *,
    config=None,
    project_root: str | Path | None = None,
    settings: PPYOLOEPrepareSettings | None = None,
    runner: PPYOLOECommandRunner | None = None,
    on_step: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> PPYOLOEPrepareResult:
    settings = settings or load_ppyoloe_prepare_settings(config)
    runner = runner or _new_runner(settings)
    root = resolve_ppyoloe_runtime_root(config, project_root)
    command_log: list[str] = []
    compatibility = RuntimeFileTransaction()
    registration = RuntimeFileTransaction()
    staging: Path | None = None
    created_target = False

    def step(message: str) -> None:
        command_log.append(str(message))
        if on_step is not None:
            on_step(str(message))

    try:
        if is_cancelled is not None and is_cancelled():
            raise PPYOLOEPreparationCancelled("PP-YOLOE 准备已取消")
        if root.exists() and not _source_available(root):
            raise RuntimeError(f"目标目录已存在但不是完整 PaddleDetection 源码，已保留原目录：{root}")
        if not root.exists():
            git_executable = shutil.which("git")
            if not git_executable:
                raise RuntimeError("当前系统未找到 git，无法拉取 PaddleDetection。")
            root.parent.mkdir(parents=True, exist_ok=True)
            staging = root.parent / f".ppyoloe.prepare-{uuid4().hex}"
            clone_command = [git_executable, "clone", "--depth", "1"]
            if settings.branch:
                clone_command.extend(["--branch", settings.branch])
            clone_command.extend([settings.repository_url, str(staging)])
            step("开始将 PaddleDetection 克隆到受控临时目录。")
            runner.run(
                clone_command,
                cwd=root.parent,
                timeout_seconds=settings.command_timeout_seconds,
                is_cancelled=is_cancelled,
                on_step=step,
            )
            if not _source_available(staging):
                raise RuntimeError("克隆完成，但仓库缺少 PP-YOLOE 所需入口。")
            staging.replace(root)
            staging = None
            created_target = True
            step("PaddleDetection 临时克隆已原子迁移到目标目录。")
        else:
            step("复用现有 PaddleDetection 目录，不执行 reset、checkout 或覆盖更新。")

        missing = _missing_modules(settings, runner, cwd=root, is_cancelled=is_cancelled)
        if missing and not settings.install_missing_dependencies:
            raise RuntimeError(f"当前配置禁止自动补依赖，缺少模块：{', '.join(missing)}")
        package_by_module = {item.module: item.package for item in settings.required_packages}
        for module_name in missing:
            package_name = package_by_module[module_name]
            step(f"安装缺失依赖：{package_name}")
            runner.run(
                [settings.python_executable, "-m", "pip", "install", package_name],
                cwd=root,
                timeout_seconds=settings.command_timeout_seconds,
                is_cancelled=is_cancelled,
                on_step=step,
            )
        requirements = root / "requirements.txt"
        if settings.install_full_requirements and requirements.is_file():
            step("按配置安装 PaddleDetection 完整 requirements.txt。")
            runner.run(
                [settings.python_executable, "-m", "pip", "install", "-r", str(requirements)],
                cwd=root,
                timeout_seconds=settings.command_timeout_seconds,
                is_cancelled=is_cancelled,
                on_step=step,
            )

        apply_ppyoloe_runtime_compatibility(root, compatibility, on_step=step)
        site_packages = _site_packages_dir(settings, runner, cwd=root, is_cancelled=is_cancelled)
        registration_path = site_packages / settings.registration_filename
        if not _registration_matches(registration_path, root):
            registration.write_text(registration_path, f"{root.resolve()}{os.linesep}")
            step(f"已注册 PP-YOLOE 源码路径：{registration_path}")
        else:
            step("当前解释器已注册该 PP-YOLOE 源码路径。")

        status = inspect_ppyoloe_runtime(
            config=config,
            project_root=project_root,
            root_override=root,
            settings=settings,
            runner=runner,
            run_probe=True,
            is_cancelled=is_cancelled,
        )
        if not status.ready:
            raise RuntimeError(status.message)
        if not _runtime_root_is_already_configured(config, root, project_root):
            _persist_runtime_dir("ppyoloe", str(root), config=config, project_root=project_root)
        compatibility.commit()
        registration.commit()
        message = status.message + (f" Paddle {status.paddle_version}。" if status.paddle_version else "")
        return PPYOLOEPrepareResult(True, False, False, status, message, tuple(command_log))
    except PPYOLOEPreparationCancelled as exc:
        cancelled = True
        failure_message = str(exc)
    except Exception as exc:
        cancelled = False
        failure_message = f"PP-YOLOE 准备失败：{exc}"

    rolled_back = compatibility.changed or registration.changed or created_target or staging is not None
    registration.rollback()
    compatibility.rollback()
    if staging is not None and staging.exists():
        _safe_remove_controlled_path(staging, root.parent)
    if created_target and root.exists():
        shutil.rmtree(root)
    status = PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.ABSENT if not root.exists() else PPYOLOERuntimeState.SOURCE_ONLY,
        str(root),
        failure_message,
        source_available=_source_available(root),
    )
    return PPYOLOEPrepareResult(False, cancelled, rolled_back, status, failure_message, tuple(command_log))


__all__ = [
    "PPYOLOEPrepareResult",
    "PPYOLOEPrepareSettings",
    "PPYOLOERuntimeState",
    "PPYOLOERuntimeStatus",
    "inspect_ppyoloe_runtime",
    "prepare_ppyoloe_runtime",
    "resolve_ppyoloe_runtime_root",
]
