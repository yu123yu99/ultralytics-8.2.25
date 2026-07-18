#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PrunePage 的辅助线程与样式。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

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
        data_config: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.ratio = ratio
        self.prune_type = prune_type
        self.data_config = data_config

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(10, "正在初始化剪枝器...")
            from yolov8.optimization.pruner import ModelPruner

            self.progress_changed.emit(30, "正在加载模型...")
            pruner = ModelPruner(self.model_path)
            if self.prune_type != "structured":
                raise ValueError("剪枝页面仅支持真实结构化通道剪枝")
            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(
                60,
                f"正在物理移除耦合通道，目标比例 {self.ratio:.0%}...",
            )
            result = pruner.pruning_pipeline(
                pruning_ratio=self.ratio,
                pruning_type=self.prune_type,
                data_config=self.data_config,
            )
            self._validate_result(result)
            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(100, "剪枝完成。")
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("PruneThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

    @staticmethod
    def _validate_result(result: Any) -> None:
        if not isinstance(result, dict):
            raise RuntimeError("剪枝器未返回结构化结果")
        if result.get("verified") is not True:
            raise RuntimeError("剪枝产物未通过语义验证")
        if result.get("quality_verified") is not True:
            raise RuntimeError("剪枝产物未通过数据集精度验收")
        output = Path(str(result.get("pruned_model_path", "")))
        if not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError("剪枝器未生成有效模型文件")
        for key in (
            "parameter_reduction_ratio",
            "macs_reduction_ratio",
            "file_reduction_ratio",
            "map50_retention",
        ):
            value = result.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(f"剪枝结果缺少有效指标: {key}")
            if float(value) <= 0.0:
                raise RuntimeError(f"剪枝指标未证明真实压缩: {key}")


__all__ = [
    "_PruneThread",
]
