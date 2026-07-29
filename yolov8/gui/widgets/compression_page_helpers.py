#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompressionPage 的辅助线程。"""
from __future__ import annotations

import logging
from dataclasses import replace

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class _CompressionThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        output_dir: str,
        methods: list[str],
        quant_type: str,
        prune_ratio: float,
        min_accuracy: float,
        data_config: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._output_dir = output_dir
        self._methods = methods
        self._quant_type = quant_type
        self._prune_ratio = prune_ratio
        self._min_accuracy = min_accuracy
        self._data_config = data_config

    def run(self) -> None:
        attached_loggers: list[tuple[logging.Logger, int]] = []
        try:
            from yolov8.optimization.compression_pipeline import CompressionPipeline
            from yolov8.optimization.compression_pipeline_config import (
                load_compression_pipeline_config,
            )
            from yolov8.optimization.compression_types import (
                CompressionMethod,
            )

            class _Handler(logging.Handler):
                def __init__(self, sig) -> None:
                    super().__init__()
                    self._sig = sig

                def emit(self, record: logging.LogRecord) -> None:
                    try:
                        self._sig.emit(self.format(record))
                    except Exception:
                        self.handleError(record)

            handler = _Handler(self.log_line)
            handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
            for logger_name in (
                "yolov8.optimization.compression_pipeline",
                "yolov8.optimization.optimizer",
            ):
                log = logging.getLogger(logger_name)
                attached_loggers.append((log, log.level))
                log.addHandler(handler)
                log.setLevel(logging.INFO)

            method_map = {
                "quantization": CompressionMethod.QUANTIZATION,
                "pruning": CompressionMethod.PRUNING,
            }
            methods = [method_map[m] for m in self._methods if m in method_map]

            base_config = load_compression_pipeline_config()
            cfg = replace(
                base_config,
                methods=methods,
                min_accuracy=self._min_accuracy,
                quantization_config={
                    **base_config.quantization_config,
                    "type": self._quant_type,
                },
                pruning_config={
                    **base_config.pruning_config,
                    "ratio": self._prune_ratio,
                },
            )

            pipeline = CompressionPipeline(model_path=self._model_path, config=cfg)
            result = pipeline.run_pipeline(
                data_config=self._data_config,
                output_dir=self._output_dir,
                should_stop=self.isInterruptionRequested,
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            logger.error("联合压缩线程执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            for log, previous_level in attached_loggers:
                log.removeHandler(handler)
                log.setLevel(previous_level)


__all__ = ["_CompressionThread"]
