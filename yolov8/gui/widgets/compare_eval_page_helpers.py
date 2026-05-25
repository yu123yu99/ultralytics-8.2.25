#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompareEvalPage 的辅助线程与样式。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

MUTED_LABEL_STYLE = "color:#9CA3AF; font-size:11px;"
SECONDARY_LABEL_STYLE = "color:#6B7280; font-size:11px;"
LOG_STYLE = "background:#0D1117; color:#6B7280; font-size:10px; border:none;"
TABLE_STYLE = (
    "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
    "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
    "QTableWidget::item:alternate{background:#111827;}"
)


class _CompareThread(QThread):
    """模型对比评估后台线程。"""

    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_paths: list[str],
        data_path: str,
        device: str,
        imgsz: int,
        parent=None,
    ):
        super().__init__(parent)
        self.model_paths = model_paths
        self.data_path = data_path
        self.device = device
        self.imgsz = imgsz

    def run(self):
        try:
            self.log_msg.emit(f"开始对比，共 {len(self.model_paths)} 个模型...")
            from yolov8.core.evaluator import ModelEvaluator

            evaluator = ModelEvaluator()
            result = evaluator.compare_models(
                model_paths=self.model_paths,
                data_config=self.data_path,
                imgsz=self.imgsz,
                device=self.device,
            )
            summary = result.get("summary", {})
            primary_metric_label = str(summary.get("primary_metric_label", "mAP50") or "mAP50")
            self.log_msg.emit(
                f"最佳{primary_metric_label}: {summary.get('best_primary_metric', 0):.4f} "
                f"({summary.get('best_primary_metric_model', 'N/A')})\n"
                f"最快推理: {summary.get('fastest', 0):.2f}ms "
                f"({summary.get('fastest_model', 'N/A')})"
            )
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("CompareThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_CompareThread",
    "LOG_STYLE",
    "MUTED_LABEL_STYLE",
    "SECONDARY_LABEL_STYLE",
    "TABLE_STYLE",
]
