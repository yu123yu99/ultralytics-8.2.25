#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DistillPage 的辅助线程与样式。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

MUTED_LABEL_STYLE = "color:#9CA3AF; font-size:11px;"
SECONDARY_LABEL_STYLE = "color:#6B7280; font-size:11px;"
ACCENT_LABEL_STYLE = "color:#00E5FF; font-size:11px; font-weight:bold;"
LOG_STYLE = "background:#0A0E1A; color:#D1D5DB; font-size:11px; border:none;"


class _DistillThread(QThread):
    """知识蒸馏训练后台线程。"""

    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        teacher: str,
        student: str,
        data: str,
        epochs: int,
        batch: int,
        lr: float,
        temperature: float,
        alpha: float,
        parent=None,
    ):
        super().__init__(parent)
        self.teacher = teacher
        self.student = student
        self.data = data
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.temperature = temperature
        self.alpha = alpha

    def run(self):
        try:
            self.log_msg.emit("正在初始化知识蒸馏训练器...")
            use_intermediate = getattr(self, "_use_intermediate", False)

            if use_intermediate:
                self.log_msg.emit(
                    "模式：已启用中间特征蒸馏。"
                )
                try:
                    from yolov8.core.intermediate_distillation import (
                        create_layer_pairs_preset,
                    )

                    layer_pairs = create_layer_pairs_preset("yolov8")
                    self.log_msg.emit(
                        f"层配对预设已加载：{len(layer_pairs)} 对。"
                    )
                    self.log_msg.emit(
                        "将附加中间层对齐元数据，"
                        "当前运行时仍会回退到输出蒸馏。"
                    )
                except Exception as exc:
                    self.log_msg.emit(
                        f"[警告] 加载层配对预设失败: {exc}。"
                        "已回退到输出蒸馏。"
                    )

            from yolov8.core.knowledge_distillation import (
                DistillationConfig,
                KnowledgeDistillationTrainer,
            )

            config = DistillationConfig(
                temperature=self.temperature,
                alpha=self.alpha,
                beta=1.0 - self.alpha,
                feature_matching=use_intermediate,
            )
            trainer = KnowledgeDistillationTrainer(
                teacher_model_path=self.teacher,
                student_model_path=self.student,
                config=config,
            )
            self.log_msg.emit(
                f"教师模型: {Path(self.teacher).name} | "
                f"学生模型: {Path(self.student).name}\n"
                f"温度={self.temperature} | Alpha={self.alpha} | "
                f"轮次={self.epochs}"
            )
            result = trainer.train_with_distillation(
                data_config=self.data,
                epochs=self.epochs,
                batch_size=self.batch,
                learning_rate=self.lr,
            )
            stats = trainer.get_statistics()
            self.log_msg.emit(
                "蒸馏完成。"
                f"最佳 mAP50={result.get('best_metrics', {}).get('map50', 0):.4f} | "
                f"耗时={stats.get('total_training_time', 0):.1f}s"
            )
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("DistillThread 执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = [
    "_DistillThread",
    "ACCENT_LABEL_STYLE",
    "LOG_STYLE",
    "MUTED_LABEL_STYLE",
    "SECONDARY_LABEL_STYLE",
]
