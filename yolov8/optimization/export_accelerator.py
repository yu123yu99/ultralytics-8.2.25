#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility accelerator facade for deployment export paths."""

import logging
from typing import Any, Optional, Type

import torch

try:
    from ultralytics import YOLO as _YOLO
except Exception:  # pragma: no cover - compatibility symbol only
    _YOLO = None

from yolov8.optimization.exporter import ModelExporter
from yolov8.utils.config import get_config_manager

YOLO = _YOLO
logger = logging.getLogger(__name__)


class ExportAccelerator:
    """Export acceleration facade backed by the unified ModelExporter."""

    def __init__(
        self,
        model_path: str,
        *,
        config_manager: Optional[Any] = None,
        exporter_class: Type[ModelExporter] = ModelExporter,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.logger = log or logger
        self.config = config_manager if config_manager is not None else get_config_manager()
        self.exporter = exporter_class(
            self.model_path,
            logger=self.logger,
            config_manager=self.config,
        )
        self.logger.info("Loaded model for export: %s", self.model_path)

    def export_tensorrt(self, imgsz: Optional[int] = None) -> str:
        """Export the model through the unified TensorRT exporter."""
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT export requires an available NVIDIA CUDA device")

        try:
            export_path = self.exporter.export_tensorrt(imgsz=imgsz)
        except Exception as exc:
            raise RuntimeError(f"TensorRT export failed: {exc}") from exc

        self.logger.info("TensorRT export completed: %s", export_path)
        return export_path

    def export_openvino(self, imgsz: Optional[int] = None) -> str:
        """Export the model through the unified OpenVINO exporter."""
        try:
            export_path = self.exporter.export_openvino(imgsz=imgsz)
        except Exception as exc:
            raise RuntimeError(f"OpenVINO export failed: {exc}") from exc

        self.logger.info("OpenVINO export completed: %s", export_path)
        return export_path


def auto_boost(model_path: str) -> str:
    """Export to the fastest available acceleration backend."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        return ExportAccelerator(model_path).export_tensorrt()

    return ExportAccelerator(model_path).export_openvino()
