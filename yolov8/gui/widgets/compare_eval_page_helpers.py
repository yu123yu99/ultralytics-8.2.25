#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompareEvalPage 的辅助线程与样式。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class _CompareThread(QThread):
    """模型对比评估后台线程。"""

    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        model_paths: list[str],
        data_path: str,
        device: str,
        imgsz: int,
        batch_size: int,
        workers: int,
        conf_threshold: float,
        iou_threshold: float,
        generate_plots: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.model_paths = model_paths
        self.data_path = data_path
        self.device = device
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.workers = workers
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.generate_plots = generate_plots

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        from yolov8.core.evaluator_batch import EvaluationCancelledError

        try:
            self.log_msg.emit(f"开始对比，共 {len(self.model_paths)} 个模型...")
            from yolov8.core.evaluator import ModelEvaluator

            if self.isInterruptionRequested():
                raise EvaluationCancelledError("模型对比已取消")
            evaluator = ModelEvaluator()
            result = evaluator.compare_models(
                model_paths=self.model_paths,
                data_config=self.data_path,
                imgsz=self.imgsz,
                device=self.device,
                batch=self.batch_size,
                workers=self.workers,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                plots=self.generate_plots,
                generate_comparison_charts=self.generate_plots,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise EvaluationCancelledError("模型对比已取消")
            summary = result.get("summary", {})
            primary_metric_label = str(summary.get("primary_metric_label", "mAP50") or "mAP50")
            self.log_msg.emit(
                f"最佳{primary_metric_label}: {summary.get('best_primary_metric', 0):.4f} "
                f"({summary.get('best_primary_metric_model', 'N/A')})\n"
                f"最快推理: {summary.get('fastest', 0):.2f}ms "
                f"({summary.get('fastest_model', 'N/A')})"
            )
            self.result_ready.emit(result)
        except EvaluationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("CompareThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_CompareThread",
]
