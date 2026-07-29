#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QuantizePage 的辅助线程与样式。"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

class _QuantizeThread(QThread):
    """量化任务后台线程。"""

    progress_changed = Signal(int, str)
    result_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        quant_type: str,
        imgsz: int,
        calibration_data: str | None = None,
        parent=None,
        optimizer_factory: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.quant_type = quant_type
        self.imgsz = imgsz
        self.calibration_data = calibration_data
        self._optimizer_factory = optimizer_factory

    def run(self) -> None:
        try:
            self.progress_changed.emit(15, "正在初始化量化器...")

            if self.quant_type not in {"int8", "fp16"}:
                raise ValueError(f"不支持的量化类型: {self.quant_type}")

            self.progress_changed.emit(35, "正在加载模型权重...")
            optimizer_factory = self._optimizer_factory
            if optimizer_factory is None:
                from yolov8.optimization.optimizer import ModelOptimizer

                optimizer_factory = ModelOptimizer
            optimizer = optimizer_factory(self.model_path)
            self.progress_changed.emit(
                60,
                f"正在执行 {self.quant_type.upper()} 量化...",
            )

            if self.quant_type == "fp16":
                out_path = optimizer.quantize_fp16(imgsz=self.imgsz)
            else:
                out_path = optimizer.quantize_int8(
                    imgsz=self.imgsz,
                    calibration_data=self.calibration_data,
                )

            if isinstance(out_path, bool) or not isinstance(
                out_path,
                (str, os.PathLike),
            ):
                raise RuntimeError("量化后端未返回有效产物路径")
            artifact = Path(out_path)
            if not artifact.is_file():
                raise RuntimeError(f"量化后端未生成有效文件: {artifact}")
            try:
                if artifact.resolve() == Path(self.model_path).resolve():
                    raise RuntimeError("量化后端错误地返回了原模型")
            except OSError as exc:
                raise RuntimeError(f"无法验证量化产物: {artifact}") from exc

            self.progress_changed.emit(100, "量化完成。")
            self.result_ready.emit(str(artifact))

        except Exception as exc:
            logger.error("QuantizeThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_QuantizeThread",
]
