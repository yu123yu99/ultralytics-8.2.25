#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training cache runtime policy helpers."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiskCachePolicy:
    requested_mode: Any
    effective_mode: Any
    image_count: int
    npy_count: int
    ready_ratio: float
    fallback_applied: bool
    message: str


def _normalize_cache_mode(value):
    if isinstance(value, bool):
        return "disk" if value else False
    text = str(value or "").strip().lower()
    if text in {"", "off", "false", "none", "0", "disabled"}:
        return False
    if text in {"disk", "ram"}:
        return text
    return "disk"


def _resolve_train_dir(data_yaml_path: str | Path) -> Path | None:
    yaml_path = Path(data_yaml_path)
    if not yaml_path.exists():
        return None
    try:
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    dataset_root = payload.get("path")
    train_entry = payload.get("train")
    if not train_entry:
        return None
    base_dir = Path(dataset_root) if dataset_root else yaml_path.parent
    if not base_dir.is_absolute():
        base_dir = (yaml_path.parent / base_dir).resolve()
    train_dir = Path(train_entry)
    if not train_dir.is_absolute():
        train_dir = (base_dir / train_dir).resolve()
    return train_dir


def _count_images(train_dir: Path, data_yaml_path: Path) -> int:
    summary_path = data_yaml_path.parent / "build_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            images = payload.get("images", {})
            train_count = int(images.get("train", 0))
            if train_count > 0:
                return train_count
        except Exception as exc:
            logger.warning("Unable to read dataset validation summary %s: %s", summary_path, exc)
    return len(iter_image_files(train_dir, recursive=True))


def analyze_disk_cache_policy(
    requested_mode,
    data_yaml_path: str | Path,
    *,
    min_ready_ratio: float = 0.95,
    min_images_for_fallback: int = 5000,
) -> DiskCachePolicy:
    mode = _normalize_cache_mode(requested_mode)
    if mode != "disk":
        return DiskCachePolicy(
            requested_mode=mode,
            effective_mode=mode,
            image_count=0,
            npy_count=0,
            ready_ratio=1.0,
            fallback_applied=False,
            message="",
        )

    yaml_path = Path(data_yaml_path)
    train_dir = _resolve_train_dir(yaml_path)
    if train_dir is None or not train_dir.exists():
        return DiskCachePolicy(
            requested_mode=mode,
            effective_mode=mode,
            image_count=0,
            npy_count=0,
            ready_ratio=1.0,
            fallback_applied=False,
            message="无法解析训练图片目录，继续使用磁盘缓存。",
        )

    image_count = _count_images(train_dir, yaml_path)
    npy_count = sum(1 for _ in train_dir.rglob("*.npy"))
    ready_ratio = (npy_count / image_count) if image_count > 0 else 1.0

    fallback = image_count >= int(min_images_for_fallback) and ready_ratio < float(min_ready_ratio)
    if fallback:
        message = (
            "检测到磁盘缓存尚未建完："
            f"{npy_count}/{image_count} ({ready_ratio:.1%})。"
            "本次训练将临时关闭 disk cache，避免首次缓存构建长时间卡在初始化阶段。"
        )
        return DiskCachePolicy(
            requested_mode=mode,
            effective_mode=False,
            image_count=image_count,
            npy_count=npy_count,
            ready_ratio=ready_ratio,
            fallback_applied=True,
            message=message,
        )

    message = (
        "磁盘缓存就绪："
        f"{npy_count}/{image_count} ({ready_ratio:.1%})。"
        "本次训练继续使用 disk cache。"
    )
    return DiskCachePolicy(
        requested_mode=mode,
        effective_mode=mode,
        image_count=image_count,
        npy_count=npy_count,
        ready_ratio=ready_ratio,
        fallback_applied=False,
        message=message,
    )


__all__ = ["DiskCachePolicy", "analyze_disk_cache_policy"]
