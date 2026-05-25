#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PrunePage 的辅助线程与样式。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

MUTED_LABEL_STYLE = "color:#9CA3AF; font-size:11px;"
SECONDARY_LABEL_STYLE = "color:#6B7280; font-size:11px;"
ACCENT_VALUE_STYLE = "color:#00E5FF; font-size:26px; font-weight:bold;"
PROGRESS_BAR_STYLE = (
    "QProgressBar { background:#111827; border-radius:4px; height:18px; }"
    "QProgressBar::chunk { background:#00E5FF; border-radius:4px; }"
)


class _PruneThread(QThread):
    """剪枝任务后台线程。"""

    progress_changed = Signal(int, str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        ratio: float,
        prune_type: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.ratio = ratio
        self.prune_type = prune_type

    def run(self) -> None:
        try:
            self.progress_changed.emit(10, "正在初始化剪枝器...")
            from yolov8.optimization.pruner import ModelPruner

            self.progress_changed.emit(30, "正在加载模型...")
            pruner = ModelPruner(self.model_path)

            display_type = {
                "unstructured": "非结构化",
                "structured": "结构化",
            }.get(self.prune_type, self.prune_type)
            self.progress_changed.emit(
                60,
                f"正在执行{display_type}剪枝，比例 {self.ratio:.0%}...",
            )
            result = pruner.pruning_pipeline(
                pruning_ratio=self.ratio,
                pruning_type=self.prune_type,
            )

            self.progress_changed.emit(100, "剪枝完成。")
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("PruneThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_PruneThread",
    "ACCENT_VALUE_STYLE",
    "MUTED_LABEL_STYLE",
    "PROGRESS_BAR_STYLE",
    "SECONDARY_LABEL_STYLE",
]
