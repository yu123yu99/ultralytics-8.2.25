#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""项目健康中心的一键安装辅助。"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from yolov8.gui.widgets.project_health_page_checks import (
    get_project_root,
    repair_config_path,
)


DEPTH_MODEL_CONFIG_KEY = "vision.depth.model_path"
UNIFIED_MODEL_DIR = "yolov8/weights"
DEFAULT_DEPTH_MODEL_PATH = f"{UNIFIED_MODEL_DIR}/midas_v21_small_256.pt"


@dataclass(frozen=True)
class DepthModelInstallResult:
    """深度模型安装结果。"""

    success: bool
    message: str
    target_path: Path
    source_path: Path | None = None
    stored_path: str = ""


class _DepthInstallConfig:
    """给 DepthEstimator 使用的最小配置适配器。"""

    def __init__(self, target_path: Path) -> None:
        self._target_path = target_path

    def get(self, key: str, default: Any = None) -> Any:
        values = {
            "vision.depth.model": "midas",
            "vision.depth.device": "cpu",
            "vision.depth.model_path": str(self._target_path),
        }
        return values.get(key, default)


def install_depth_model(
    project_root: Path | None = None,
    target_path: str | Path | None = None,
    loader_cls: type | None = None,
) -> DepthModelInstallResult:
    """复用或下载 MiDaS 深度模型，并把有效路径写回 config.yaml。"""
    root = (project_root or get_project_root()).resolve()
    requested_target = _resolve_requested_target(root, target_path)

    if _is_valid_checkpoint(requested_target):
        stored_path = repair_config_path(DEPTH_MODEL_CONFIG_KEY, requested_target, root)
        return DepthModelInstallResult(
            success=True,
            message=f"深度模型路径已有效：{stored_path}",
            target_path=requested_target,
            source_path=requested_target,
            stored_path=stored_path,
        )

    source_path = _find_cached_midas_checkpoint(root)
    if source_path is None:
        try:
            _download_midas_checkpoint(requested_target, loader_cls=loader_cls)
        except Exception as exc:
            return DepthModelInstallResult(
                success=False,
                message=f"深度模型下载失败：{exc}",
                target_path=requested_target,
            )
        source_path = _find_cached_midas_checkpoint(root)

    if source_path is None:
        return DepthModelInstallResult(
            success=False,
            message="未找到可安装的 MiDaS 权重，请检查网络或 PyTorch Hub 缓存目录。",
            target_path=requested_target,
        )

    install_target = _choose_install_target(root, requested_target, source_path)
    try:
        install_target.parent.mkdir(parents=True, exist_ok=True)
        if source_path.resolve() != install_target.resolve():
            _copy_checkpoint_atomically(source_path, install_target)
        if not _is_valid_checkpoint(install_target):
            raise OSError(f"安装后的模型文件无效: {install_target}")
        stored_path = repair_config_path(DEPTH_MODEL_CONFIG_KEY, install_target, root)
    except Exception as exc:
        return DepthModelInstallResult(
            success=False,
            message=f"深度模型安装失败：{exc}",
            target_path=install_target,
            source_path=source_path,
        )

    return DepthModelInstallResult(
        success=True,
        message=f"深度模型已安装并写回配置：{stored_path}",
        target_path=install_target,
        source_path=source_path,
        stored_path=stored_path,
    )


def _resolve_requested_target(root: Path, target_path: str | Path | None) -> Path:
    if target_path is not None:
        path = Path(target_path)
    else:
        raw_path = _read_config_value(root, DEPTH_MODEL_CONFIG_KEY) or DEFAULT_DEPTH_MODEL_PATH
        path = Path(str(raw_path))
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


def _read_config_value(root: Path, dotted_key: str) -> Any:
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        return None

    try:
        import yaml

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None

    current: Any = data
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _find_cached_midas_checkpoint(root: Path) -> Path | None:
    checkpoint_dir = root / "yolov8" / "weights" / "hub" / "checkpoints"
    if not checkpoint_dir.exists():
        return None

    candidates: list[Path] = []
    for pattern in ("midas*.pt", "dpt*.pt"):
        candidates.extend(checkpoint_dir.glob(pattern))
    candidates = [path for path in candidates if _is_valid_checkpoint(path)]
    if not candidates:
        return None

    def sort_key(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        preferred = 0 if name == "midas_v21_small_256.pt" else 1
        return preferred, -path.stat().st_size, name

    return sorted(candidates, key=sort_key)[0].resolve()


def _is_valid_checkpoint(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _copy_checkpoint_atomically(source_path: Path, target_path: Path) -> None:
    staged_path = target_path.with_name(
        f".{target_path.name}.staging-{uuid4().hex}"
    )
    try:
        shutil.copy2(source_path, staged_path)
        if not _is_valid_checkpoint(staged_path):
            raise OSError(f"复制得到的模型文件无效: {staged_path}")
        os.replace(staged_path, target_path)
    finally:
        staged_path.unlink(missing_ok=True)


def _download_midas_checkpoint(target_path: Path, loader_cls: type | None = None) -> None:
    if loader_cls is None:
        from yolov8.vision.depth_learning.depth_estimator import DepthEstimator

        loader_cls = DepthEstimator

    estimator = loader_cls(_DepthInstallConfig(target_path))
    estimator.load()


def _choose_install_target(root: Path, requested_target: Path, source_path: Path) -> Path:
    unified_dir = (root / UNIFIED_MODEL_DIR).resolve()
    if (
        requested_target.parent.resolve() == unified_dir
        and requested_target.name.lower() == source_path.name.lower()
    ):
        return requested_target
    return unified_dir / source_path.name


__all__ = [
    "DEFAULT_DEPTH_MODEL_PATH",
    "DEPTH_MODEL_CONFIG_KEY",
    "DepthModelInstallResult",
    "UNIFIED_MODEL_DIR",
    "install_depth_model",
]
