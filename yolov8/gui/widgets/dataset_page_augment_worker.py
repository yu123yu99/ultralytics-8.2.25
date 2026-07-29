#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide worker for the transactional dataset augmentation service."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal


logger = logging.getLogger(__name__)


class _AugmentThread(QThread):
    """Run the shared augmentation service without blocking the GUI."""

    log_msg = Signal(str)
    progress = Signal(int)
    result_ready = Signal(dict)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        lbl_dir: str,
        out_dir: str,
        n_per_img: int,
        copy_orig: bool,
        ops: dict,
        parent=None,
        *,
        task_type: str | None = None,
        overwrite: bool | None = None,
        cfg: Any = None,
    ) -> None:
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._lbl_dir = Path(lbl_dir)
        self._out_dir = Path(out_dir) if out_dir else None
        self._n_per_img = n_per_img
        self._copy_orig = copy_orig
        self._ops = dict(ops)
        self._task_type = task_type
        self._overwrite = overwrite
        self._cfg = cfg

    def run(self) -> None:
        try:
            from yolov8.data.dataset_augmentation_config import (
                DatasetAugmentationSettings,
            )
            from yolov8.data.dataset_augmenter import DatasetAugmenter

            settings = DatasetAugmentationSettings.from_config(self._cfg)
            out_base = (
                self._out_dir
                if self._out_dir is not None
                else self._img_dir.parent / settings.output_dirname
            )
            self.log_msg.emit(
                f"共待处理数据集 | 每图 {self._n_per_img} 次 | 输出: {out_base}"
            )
            augmenter = DatasetAugmenter(
                str(self._img_dir),
                str(self._lbl_dir),
                output_dir=str(out_base),
                operations=self._ops,
                task_type=self._task_type,
                cfg=self._cfg,
            )
            result = augmenter.augment_dataset(
                self._n_per_img,
                self._copy_orig,
                overwrite=self._overwrite,
                progress=lambda current, total: self.progress.emit(
                    int(current / total * 100) if total else 100
                ),
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "数据增强失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("数据增强已取消")
                else:
                    self.error_occurred.emit(message)
                return
            if result.get("status") == "unchanged":
                self.log_msg.emit("输入与现有增强结果一致，已复用验证通过的输出。")
            self.log_msg.emit(
                "增强完成：原始 {total}，生成 {generated}，复制 {copied}，失败 {failed}".format(
                    total=int(result.get("total_images", 0)),
                    generated=int(result.get("augmented_images", 0)),
                    copied=int(result.get("copied_images", 0)),
                    failed=int(result.get("failed_augmentations", 0)),
                )
            )
            self.log_msg.emit(f"增强报告: {result.get('report_file', '')}")
            self.progress.emit(100)
            self.result_ready.emit(result)
        except Exception as exc:
            logger.exception("数据增强线程异常")
            self.error_occurred.emit(str(exc))


def _flip_labels(labels_raw: str, axis: str) -> str:
    from yolov8.data.dataset_augmenter import flip_yolo_labels

    return flip_yolo_labels(labels_raw, axis).rstrip("\n")


def _rotate_img_labels(image, labels_raw: str, angle: float):
    from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
    from yolov8.data.dataset_augmenter import rotate_yolo_image_and_labels

    settings = DatasetAugmentationSettings.from_config()
    return rotate_yolo_image_and_labels(
        image,
        labels_raw,
        angle,
        min_box_size=settings.min_box_size,
    )


def _make_mosaic(picks: list, lbl_dir: Path, width: int, height: int):
    from yolov8.data.dataset_augmenter import make_yolo_mosaic

    return make_yolo_mosaic(picks, lbl_dir, width, height)


__all__ = ["_AugmentThread", "_flip_labels", "_make_mosaic", "_rotate_img_labels"]
