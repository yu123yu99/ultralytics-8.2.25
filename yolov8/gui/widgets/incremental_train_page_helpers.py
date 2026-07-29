#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增量训练页面后台线程。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class _IncrementalThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        data_config: str,
        epochs: int,
        batch: int,
        lr: float,
        use_distill: bool,
        freeze: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._data_config = data_config
        self._epochs = epochs
        self._batch = batch
        self._lr = lr
        self._use_distill = use_distill
        self._freeze = freeze

    def run(self) -> None:
        handler: logging.Handler | None = None
        trainer = None
        training_logger = logging.getLogger("yolov8.core.incremental_train")
        try:
            class _SignalHandler(logging.Handler):
                def __init__(self, sig) -> None:
                    super().__init__()
                    self._sig = sig

                def emit(self, record: logging.LogRecord) -> None:
                    try:
                        self._sig.emit(self.format(record))
                    except Exception:
                        self.handleError(record)

            handler = _SignalHandler(self.log_line)
            handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
            training_logger.addHandler(handler)
            training_logger.setLevel(logging.INFO)

            from yolov8.core.incremental_train import create_incremental_trainer

            self.log_line.emit(
                f"正在初始化增量训练器 | 基础模型: {Path(self._model_path).name}"
            )
            if self._freeze > 0:
                freeze_info = f"冻结 {self._freeze} 层"
            else:
                freeze_info = "全部层参与训练"
            self.log_line.emit(
                "训练参数 | "
                f"轮数={self._epochs}, 批大小={self._batch}, 学习率={self._lr:.6f}, "
                f"知识蒸馏={'开启' if self._use_distill else '关闭'}, {freeze_info}"
            )

            trainer = create_incremental_trainer(
                model_path=self._model_path,
                use_knowledge_distillation=self._use_distill,
            )
            result = trainer.train_incremental(
                new_data_config=self._data_config,
                epochs=self._epochs,
                batch_size=self._batch,
                learning_rate=self._lr,
                freeze=self._freeze,
            )
            if not result.get("success"):
                raise RuntimeError(str(result.get("error") or "incremental training failed"))
            stats = trainer.get_statistics()
            self.log_line.emit(
                "增量训练完成 | "
                f"耗时={stats.get('total_training_time', 0):.1f}s | "
                f"遗忘告警={stats.get('forgetting_detected_count', 0)}"
            )
            result["_stats"] = stats
            self.finished_ok.emit(result)
        except Exception as exc:
            logger.error("IncrementalThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            if handler is not None:
                training_logger.removeHandler(handler)
            cleanup = getattr(trainer, "cleanup", None)
            if callable(cleanup):
                cleanup()


class _ForgettingEvalThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        new_model_path: str,
        test_data: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._new_model_path = new_model_path
        self._test_data = test_data

    def run(self) -> None:
        trainer = None
        try:
            from yolov8.core.incremental_train import create_incremental_trainer

            self.log_line.emit(
                "Evaluating forgetting | loading base and updated checkpoints..."
            )
            trainer = create_incremental_trainer(
                model_path=self._model_path,
                use_knowledge_distillation=False,
            )
            try:
                from ultralytics import YOLO

                trainer.current_model = YOLO(self._new_model_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to load updated model for forgetting evaluation: {self._new_model_path}"
                ) from exc

            result = trainer.evaluate_forgetting(test_data_config=self._test_data)
            metric_label = str(result.get("metric_label") or "mAP50")
            base_metric = float(result.get("base_metric", result.get("base_map50", 0.0)))
            current_metric = float(result.get("current_metric", result.get("current_map50", 0.0)))
            self.log_line.emit(
                "Evaluation finished | "
                f"base {metric_label}={base_metric:.4f} | "
                f"current {metric_label}={current_metric:.4f} | "
                f"forgetting={result.get('forgetting_rate', 0):.1f}%"
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            logger.error("ForgettingEvalThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            cleanup = getattr(trainer, "cleanup", None)
            if callable(cleanup):
                cleanup()


__all__ = [
    "_ForgettingEvalThread",
    "_IncrementalThread",
]
