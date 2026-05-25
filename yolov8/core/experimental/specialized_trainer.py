#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scene-specialized feedback collector with an explicit capability gate."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import cv2

from yolov8.core.specialized_trainer import (
    SpecializedTrainerStatus,
    SpecializedTrainerUnavailableError,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default=default)
        except TypeError:
            return getter(key, default)
    return default


class SpecializedTrainer:
    """Collect VLM feedback while marking fine-tuning as unavailable."""

    def __init__(self, data_root: str | Path | None = None, config: Any | None = None) -> None:
        self.config = config or get_config_manager()
        self.path_helper = get_path_helper()
        configured_root = data_root or _config_value(self.config, "specialized_trainer.data_root")
        if configured_root:
            self.data_root = self.path_helper.resolve_data_path(configured_root, create=True)
        else:
            self.data_root = self.path_helper.get_path("paths.specialized_data.root", create=True)

        self.image_dir = self.data_root / "images"
        self.label_dir = self.data_root / "labels"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.label_dir.mkdir(parents=True, exist_ok=True)
        self.min_samples_to_tune = int(_config_value(self.config, "specialized_trainer.min_samples_to_tune") or 0)

    def capability_status(self) -> SpecializedTrainerStatus:
        return SpecializedTrainerStatus(
            available=False,
            reason="scene-specialized fine-tuning pipeline is not wired to a production trainer",
            mitigation="collect feedback samples, then use incremental training or the standard training workflow",
        )

    def is_available(self) -> bool:
        return self.capability_status().available

    def collect_vlm_feedback(self, frame: Any, vlm_result: str, detections: Iterable[Any]) -> dict[str, str]:
        timestamp = int(time.time() * 1000)
        img_path = self.image_dir / f"vlm_fb_{timestamp}.jpg"
        lbl_path = self.label_dir / f"vlm_fb_{timestamp}.json"

        if frame is None:
            raise ValueError("frame cannot be None when collecting specialized training feedback")
        if not cv2.imwrite(str(img_path), frame):
            raise OSError(f"failed to write specialized feedback image: {img_path}")

        feedback_data = {
            "vlm_description": vlm_result,
            "original_detections": list(detections or []),
            "timestamp": timestamp,
        }
        lbl_path.write_text(json.dumps(feedback_data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Specialized feedback sample collected: image={img_path} label={lbl_path}")

        if self.min_samples_to_tune > 0 and len(list(self.image_dir.glob("*.jpg"))) >= self.min_samples_to_tune:
            self._trigger_background_finetuning()

        return {"image": str(img_path), "label": str(lbl_path)}

    def _trigger_background_finetuning(self) -> None:
        status = self.capability_status()
        logger.warning(
            "Specialized fine-tuning unavailable: reason=%s mitigation=%s data_root=%s",
            status.reason,
            status.mitigation,
            self.data_root,
        )
        raise SpecializedTrainerUnavailableError(status.reason)


specialized_trainer = SpecializedTrainer()

__all__ = ["SpecializedTrainer", "specialized_trainer"]
