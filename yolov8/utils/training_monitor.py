#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练监控模块（兼容层）

说明：
- 早期版本使用 `utils/training_monitor.py` 提供训练监控能力；
- 现在核心实现已整合到 `performance_monitor.py` / `realtime_dashboard.py` 中；
- 本文件作为**兼容层**，为现有代码（例如 `core/train.py`）提供
  `create_training_monitor(...)` 这一工厂函数，内部复用新的监控实现。
"""

from typing import Any, Optional
import logging
from pathlib import Path

try:
    # 优先使用标准化日志
    from yolov8.utils.common.standardized_logger import get_logger as _get_logger
except Exception:  # pragma: no cover - 回退到标准 logging
    _get_logger = None

try:
    from .realtime_dashboard import (
        RealtimeDashboard,
        TrainingMonitor as _DashboardTrainingMonitor,
        create_dashboard,
    )

    _DASHBOARD_AVAILABLE = True
except Exception:
    # Fallback: keep training importable even if optional dashboard module is missing.
    _DASHBOARD_AVAILABLE = False
    RealtimeDashboard = object  # type: ignore

    class _DashboardTrainingMonitor:  # type: ignore
        """Minimal no-op monitor used when realtime dashboard is unavailable."""

        def __init__(self, dashboard=None):
            self.dashboard = dashboard

        def update(self, *args, **kwargs):
            return None

    def create_dashboard(logger=None):  # type: ignore
        return None


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    """确保有一个可用的 logger。"""
    if logger is not None:
        return logger
    fallback_logger = logging.getLogger(__name__)
    if _get_logger is not None:
        try:
            return _get_logger(__name__)
        except Exception as _e:
            fallback_logger.debug("TrainingMonitor logger initialization failed: %s", _e, exc_info=True)
    return fallback_logger


class _TrainingMonitorAdapter:
    """Expose a stable training lifecycle over optional dashboard backends."""

    def __init__(
        self,
        backend: Any,
        logger: logging.Logger,
    ) -> None:
        self.backend = backend
        self.logger = logger
        self.total_epochs: Optional[int] = None
        self.current_epoch = 0
        self.latest_metrics: dict[str, float] = {}
        self.finished = False
        self.success: Optional[bool] = None

    def _call_backend(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(self.backend, method_name, None)
        if not callable(method):
            return None
        try:
            return method(*args, **kwargs)
        except Exception as exc:
            self.logger.debug(
                "Training monitor backend %s failed: %s",
                method_name,
                exc,
                exc_info=True,
            )
            return None

    def start_training(self, total_epochs: int) -> None:
        self.total_epochs = int(total_epochs)
        self.finished = False
        self.success = None
        self._call_backend("start_training", self.total_epochs)

    def update_epoch(self, epoch: int, metrics: Optional[dict[str, float]] = None) -> None:
        self.current_epoch = int(epoch)
        self.latest_metrics = dict(metrics or {})
        if callable(getattr(self.backend, "update_epoch", None)):
            self._call_backend(
                "update_epoch",
                self.current_epoch,
                self.latest_metrics,
            )
            return
        self._call_backend(
            "update",
            epoch=self.current_epoch,
            metrics=self.latest_metrics,
        )

    def update(self, *args: Any, **kwargs: Any) -> Any:
        return self._call_backend("update", *args, **kwargs)

    def finish_training(self, success: bool = True) -> None:
        self.finished = True
        self.success = bool(success)
        self._call_backend("finish_training", success=self.success)

    def save_metrics(self) -> Any:
        return self._call_backend("save_metrics")


def create_training_monitor(
    logger: Optional[logging.Logger] = None,
    save_dir: Optional[str] = None,
) -> _TrainingMonitorAdapter:
    """
    创建训练监控器实例。

    Args:
        logger: 日志记录器（可选）
        save_dir: 日志/报告保存目录（当前主要用于保持接口一致，可选）

    Returns:
        TrainingMonitor 实例（包装了统一的性能监控仪表板）
    """
    logger = _ensure_logger(logger)

    # 目前 performance_monitor 使用的是内存+可选文件输出，这里主要是为了兼容接口，
    # 因此 save_dir 仅用于未来扩展，不强制要求存在。
    if save_dir:
        try:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        except Exception as e:  # 不因目录问题中断训练
            logger.debug(f"创建训练监控目录失败（忽略）: {e}")

    # create_dashboard 返回的是 PerformanceMonitor 实例（即 RealtimeDashboard）
    if _DASHBOARD_AVAILABLE:
        dashboard: RealtimeDashboard = create_dashboard(logger=logger)
        monitor = _DashboardTrainingMonitor(dashboard=dashboard)
        logger.debug("TrainingMonitor 已通过 performance_monitor/realtime_dashboard 初始化")
    else:
        monitor = _DashboardTrainingMonitor(dashboard=None)
        logger.debug("TrainingMonitor: realtime_dashboard 不可用，已启用 no-op 兼容实现")
    return _TrainingMonitorAdapter(monitor, logger)


__all__ = ["create_training_monitor"]
