#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for preserving and validating resumable YOLO checkpoints."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


RESUME_CHECKPOINT_NAME = "resume_last.pt"


@dataclass(frozen=True)
class CheckpointState:
    path: Path
    exists: bool
    epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    has_optimizer: bool = False
    has_scaler: bool = False
    has_ema: bool = False
    error: str = ""

    @property
    def resumable(self) -> bool:
        return self.exists and isinstance(self.epoch, int) and self.epoch >= 0 and self.has_optimizer

    @property
    def stripped(self) -> bool:
        return self.exists and self.epoch == -1 and not self.has_optimizer


def inspect_checkpoint(path: str | Path) -> CheckpointState:
    """Inspect whether a checkpoint still contains resumable training state."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return CheckpointState(path=checkpoint_path, exists=False, error="checkpoint does not exist")

    try:
        from yolov8.utils.security import safe_torch_load

        ckpt = safe_torch_load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return CheckpointState(path=checkpoint_path, exists=True, error=str(exc))

    train_args = ckpt.get("train_args") or {}
    epoch = ckpt.get("epoch")
    total_epochs = train_args.get("epochs")
    return CheckpointState(
        path=checkpoint_path,
        exists=True,
        epoch=epoch if isinstance(epoch, int) else None,
        total_epochs=total_epochs if isinstance(total_epochs, int) else None,
        has_optimizer=ckpt.get("optimizer") is not None,
        has_scaler=ckpt.get("scaler") is not None,
        has_ema=ckpt.get("ema") is not None,
    )


def resume_checkpoint_path(save_dir: str | Path | None) -> Path | None:
    """Return the sidecar resume checkpoint path for a training run directory."""
    if not save_dir:
        return None
    weights_dir = Path(save_dir) / "weights"
    return weights_dir / RESUME_CHECKPOINT_NAME


def preserve_resume_checkpoint(save_dir: str | Path | None) -> CheckpointState:
    """
    Copy the still-unstripped last.pt to resume_last.pt before final cleanup.

    Ultralytics strips optimizer/scaler metadata from last.pt during final_eval.
    The copy made here is the file users should select for true resume.
    """
    target_path = resume_checkpoint_path(save_dir)
    if target_path is None:
        return CheckpointState(path=Path(RESUME_CHECKPOINT_NAME), exists=False, error="save_dir is empty")

    source_path = target_path.with_name("last.pt")
    if not source_path.exists():
        return CheckpointState(path=source_path, exists=False, error="last.pt does not exist")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    return inspect_checkpoint(target_path)


def find_resume_sidecar(checkpoint_path: str | Path) -> Path:
    """Return the sibling resume checkpoint for a selected last.pt path."""
    path = Path(checkpoint_path)
    return path.with_name(RESUME_CHECKPOINT_NAME)


def resolve_resume_checkpoint(checkpoint_path: str | Path) -> tuple[Path, str, CheckpointState]:
    """
    Resolve a user-selected checkpoint to a resumable sidecar when possible.

    Returns:
        (path_to_use, warning_message, inspected_state)
    """
    selected_path = Path(checkpoint_path)
    selected_state = inspect_checkpoint(selected_path)
    if selected_state.resumable:
        return selected_path, "", selected_state

    sidecar_path = find_resume_sidecar(selected_path)
    if sidecar_path != selected_path:
        sidecar_state = inspect_checkpoint(sidecar_path)
        if sidecar_state.resumable:
            return (
                sidecar_path,
                f"所选 {selected_path.name} 已不是可恢复断点，已自动切换到 {sidecar_path.name} 继续训练。",
                sidecar_state,
            )

    return selected_path, "", selected_state


def format_non_resumable_reason(state: CheckpointState) -> str:
    """Create a user-facing explanation for a non-resumable checkpoint."""
    if not state.exists:
        return f"断点文件不存在：{state.path}"
    if state.error:
        return f"断点文件无法读取：{state.path}。原因：{state.error}"
    return (
        f"当前勾选了断点续训，但 {state.path} 不是可恢复 checkpoint "
        f"(epoch={state.epoch}, optimizer={state.has_optimizer}, scaler={state.has_scaler})。"
        "如果您是想基于该模型继续训练，请取消勾选【从断点继续训练】；"
        f"如果是中途暂停后恢复，请选择同目录下的 {RESUME_CHECKPOINT_NAME}。"
    )


__all__ = [
    "CheckpointState",
    "RESUME_CHECKPOINT_NAME",
    "find_resume_sidecar",
    "format_non_resumable_reason",
    "inspect_checkpoint",
    "preserve_resume_checkpoint",
    "resolve_resume_checkpoint",
    "resume_checkpoint_path",
]
