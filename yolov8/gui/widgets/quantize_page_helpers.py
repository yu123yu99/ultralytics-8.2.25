#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QuantizePage 的辅助线程与样式。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

MUTED_LABEL_STYLE = "color:#9CA3AF; font-size:11px;"
SECONDARY_LABEL_STYLE = "color:#6B7280; font-size:11px;"
ACCENT_LABEL_STYLE = "color:#00E5FF; font-size:12px; font-weight:bold;"
PROGRESS_BAR_STYLE = (
    "QProgressBar{background:#111827;border-radius:4px;height:18px;}"
    "QProgressBar::chunk{background:#00E5FF;border-radius:4px;}"
)


class _QuantizeThread(QThread):
    """量化任务后台线程。"""

    progress_changed = Signal(int, str)
    result_ready = Signal(str)
    error_occurred = Signal(str)
    hybrid_metrics = Signal(dict)

    def __init__(
        self,
        model_path: str,
        quant_type: str,
        imgsz: int,
        threshold: float = 0.7,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.quant_type = quant_type
        self.imgsz = imgsz
        self.threshold = threshold

    def run(self) -> None:
        try:
            self.progress_changed.emit(15, "正在初始化量化器...")

            if self.quant_type == "hybrid":
                self.progress_changed.emit(20, "正在加载模型并执行敏感度分析...")
                import torch
                from yolov8.utils.security import safe_torch_load

                checkpoint = safe_torch_load(
                    self.model_path,
                    map_location="cpu",
                    weights_only=False,
                )
                if isinstance(checkpoint, dict):
                    model = checkpoint.get("ema") or checkpoint.get("model")
                else:
                    model = checkpoint

                inner_model = getattr(model, "model", None)
                if isinstance(inner_model, torch.nn.Module):
                    model = inner_model
                model = model.float() if hasattr(model, "float") else model

                self.progress_changed.emit(40, "正在分析各层敏感度...")
                from yolov8.optimization.hybrid_precision_optimizer import (
                    HybridPrecisionOptimizer,
                )

                optimizer = HybridPrecisionOptimizer(model)
                optimizer.analyze_sensitivity()

                self.progress_changed.emit(
                    70,
                    f"正在应用混合精度策略（阈值={self.threshold}）...",
                )
                optimizer.apply_mixed_precision(threshold=self.threshold)
                metrics = optimizer.get_quant_metrics()

                fp16_layers = sum(
                    1
                    for value in optimizer.sensitivity_map.values()
                    if value > self.threshold
                )
                int8_layers = len(optimizer.sensitivity_map) - fp16_layers
                metrics.update(
                    {
                        "fp16_layers": fp16_layers,
                        "int8_layers": int8_layers,
                        "total_layers": len(optimizer.sensitivity_map),
                        "threshold": self.threshold,
                    }
                )
                self.hybrid_metrics.emit(metrics)
                self.progress_changed.emit(100, "混合量化完成。")
                self.result_ready.emit(self.model_path)
                return

            from yolov8.optimization.quantizer import ModelQuantizer

            self.progress_changed.emit(35, "正在加载模型权重...")
            quantizer = ModelQuantizer(self.model_path)
            self.progress_changed.emit(
                60,
                f"正在执行 {self.quant_type.upper()} 量化...",
            )

            imgsz_kwarg = {"imgsz": self.imgsz}
            if self.quant_type == "dynamic":
                out_path = quantizer.dynamic_quantization()
            elif self.quant_type == "fp16":
                out_path = quantizer.quantize_fp16(**imgsz_kwarg)
            else:
                out_path = quantizer.quantize_int8(**imgsz_kwarg)

            self.progress_changed.emit(100, "量化完成。")
            self.result_ready.emit(out_path)

        except Exception as exc:
            logger.error("QuantizeThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_QuantizeThread",
    "ACCENT_LABEL_STYLE",
    "MUTED_LABEL_STYLE",
    "PROGRESS_BAR_STYLE",
    "SECONDARY_LABEL_STYLE",
]
