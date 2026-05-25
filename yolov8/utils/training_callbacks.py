#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练回调模块（兼容层）

说明：
- 为 `core/train.py` 提供 `create_training_monitor_callback(...)` 接口；
- 该回调会在 Ultralytics YOLO 训练过程中，将关键信息同步到 TrainingMonitor
  和 TrainingProgressRecorder（如果存在），用于实时监控与进度记录；
- 设计为**尽量健壮**：所有与 trainer/metrics 相关的访问都包裹在 try/except 中，
  即使 Ultralytics 内部接口变更，也不会导致训练崩溃。
"""

from typing import Optional, Any, Dict
import logging

try:
    from yolov8.utils.common.standardized_logger import get_logger as _get_logger
except Exception:  # pragma: no cover
    _get_logger = None


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    fallback_logger = logging.getLogger(__name__)
    if _get_logger is not None:
        try:
            return _get_logger(__name__)
        except Exception as _e:
            fallback_logger.debug("TrainingMonitorCallback logger initialization failed: %s", _e, exc_info=True)
    return fallback_logger


class TrainingMonitorCallback:
    """
    训练监控回调

    挂载到 Ultralytics YOLO 的回调系统中，自动同步：
    - 当前 epoch
    - 训练/验证损失
    - mAP、precision、recall 等指标（如果可用）
    """

    def __init__(
        self,
        training_monitor: Any,
        logger: Optional[logging.Logger] = None,
        progress_recorder: Optional[Any] = None,
    ) -> None:
        self.monitor = training_monitor
        self.logger = _ensure_logger(logger)
        self.progress_recorder = progress_recorder
        self._total_epochs: Optional[int] = None

    # ---- Ultralytics 回调接口 ----

    def on_train_start(self, trainer: Any) -> None:
        """训练开始时调用。"""
        try:
            # 尝试从 trainer 中获取总 epochs
            total_epochs = None
            args = getattr(trainer, "args", None)
            if args is not None:
                total_epochs = getattr(args, "epochs", None)
            if total_epochs is None:
                total_epochs = getattr(trainer, "epochs", None)

            if isinstance(total_epochs, int) and total_epochs > 0:
                self._total_epochs = total_epochs
                if hasattr(self.monitor, "start_training"):
                    self.monitor.start_training(total_epochs)
                self.logger.debug(f"TrainingMonitorCallback: 训练开始，总轮数={total_epochs}")
        except Exception as e:
            self.logger.debug(f"TrainingMonitorCallback.on_train_start 处理失败（忽略）: {e}")

    def on_train_epoch_end(self, trainer: Any) -> None:
        """每个 train epoch 结束时调用。"""
        try:
            epoch = getattr(trainer, "epoch", None)
            metrics = self._extract_metrics(trainer)

            if hasattr(self.monitor, "update_epoch") and epoch is not None:
                # Ultralytics 中 epoch 往往从 0 开始，展示时从 1 开始更直观
                self.monitor.update_epoch(int(epoch) + 1, metrics)

            # 同步到进度记录器（如果存在）
            if self.progress_recorder is not None:
                try:
                    self.progress_recorder.record_epoch(
                        epoch=int(epoch) + 1 if epoch is not None else None,
                        metrics=metrics,
                    )
                except Exception as e:
                    self.logger.debug(f"TrainingProgressRecorder.record_epoch 失败（忽略）: {e}")
        except Exception as e:
            self.logger.debug(f"TrainingMonitorCallback.on_train_epoch_end 处理失败（忽略）: {e}")

    def on_fit_epoch_end(self, trainer: Any) -> None:
        """
        部分 Ultralytics 版本会在 fit epoch 结束时提供更完整的指标，
        这里与 on_train_epoch_end 复用同一套逻辑。
        """
        try:
            self.on_train_epoch_end(trainer)
        except Exception as e:
            self.logger.debug(f"TrainingMonitorCallback.on_fit_epoch_end 处理失败（忽略）: {e}")

    def on_train_end(self, trainer: Any) -> None:
        """训练结束时调用。"""
        try:
            if hasattr(self.monitor, "finish_training"):
                self.monitor.finish_training(success=True)
        except Exception as e:
            self.logger.debug(f"TrainingMonitorCallback.on_train_end 处理失败（忽略）: {e}")

    # ---- 内部工具方法 ----

    def _extract_metrics(self, trainer: Any) -> Dict[str, float]:
        """
        尽可能从 trainer 中提取有用的指标。
        不同版本的 Ultralytics 结构可能不同，这里做“尽力而为”的兼容处理。
        """
        metrics: Dict[str, float] = {}
        try:
            # 1. 直接从 trainer.metrics 获取（部分版本）
            raw_metrics = getattr(trainer, "metrics", None)
            if isinstance(raw_metrics, dict):
                for k, v in raw_metrics.items():
                    if isinstance(v, (int, float)):
                        metrics[str(k)] = float(v)

            # 2. 从 trainer.tloss / trainer.loss 等属性提取
            for attr in ("tloss", "loss", "loss_items"):
                val = getattr(trainer, attr, None)
                if isinstance(val, (int, float)):
                    metrics.setdefault("train_loss", float(val))

            # 3. 从 validator 相关对象中提取（如果有）
            validator = getattr(trainer, "validator", None)
            if validator is not None:
                for name in ("metrics", "results"):
                    vm = getattr(validator, name, None)
                    if isinstance(vm, dict):
                        for k, v in vm.items():
                            if isinstance(v, (int, float)):
                                metrics.setdefault(str(k), float(v))
        except Exception as e:
            # 任何解析失败都不会影响训练
            self.logger.debug("TrainingMonitorCallback metrics extraction failed: %s", e, exc_info=True)

        return metrics


def create_training_monitor_callback(
    training_monitor: Any,
    logger: Optional[logging.Logger] = None,
    progress_recorder: Optional[Any] = None,
) -> TrainingMonitorCallback:
    """
    创建训练监控回调实例。

    Args:
        training_monitor: TrainingMonitor 实例（由 utils.training_monitor.create_training_monitor 创建）
        logger: 日志记录器
        progress_recorder: 训练进度记录器（可选）

    Returns:
        TrainingMonitorCallback 实例
    """
    return TrainingMonitorCallback(
        training_monitor=training_monitor,
        logger=logger,
        progress_recorder=progress_recorder,
    )


__all__ = ["TrainingMonitorCallback", "create_training_monitor_callback"]
