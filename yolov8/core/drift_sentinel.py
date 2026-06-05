#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/drift_sentinel.py — 模型漂移检测哨兵

职责：
  - 滑动窗口跟踪推理置信度均值
  - 与基线对比，若下降超过阈值触发漂移告警
  - 漂移检测以纯 Python 实现，无 Qt/GUI 依赖
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class DriftEvent:
    """漂移事件数据结构。"""
    triggered_at: float
    baseline_conf: float      # 基线置信度均值
    current_conf: float       # 当前滑动窗口置信度均值
    drop_pct: float           # 下降百分比
    sample_count: int         # 当前窗口样本数


class DriftSentinel:
    """
    模型置信度漂移检测哨兵（线程安全，单例友好）。

    用法::

        sentinel = DriftSentinel(threshold_pct=10.0)
        sentinel.on_drift(lambda event: print("漂移:", event))
        sentinel.start()

        # 每帧推理后：
        sentinel.record(conf=0.82)
        # 或批量：
        sentinel.record_batch([0.80, 0.85, 0.78])
    """

    _instance: Optional["DriftSentinel"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "DriftSentinel":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(
        self,
        window_size: Optional[int] = None,         # 滑动窗口样本数
        baseline_samples: Optional[int] = None,    # 初始基线建立所需样本数
        threshold_pct: Optional[float] = None,    # 触发阈值（下降百分比）
        cooldown_sec: Optional[float] = None,    # 漂移事件冷却时间（秒）
    ) -> None:
        try:
            from yolov8.utils.config import get_config
            cfg = get_config()
        except Exception:
            cfg = None

        def g(key, default):
            if cfg is None:
                return default
            try:
                parts = key.split(".")
                curr = cfg
                for p in parts:
                    if hasattr(curr, "get"):
                        curr = curr.get(p)
                    elif isinstance(curr, dict):
                        curr = curr.get(p)
                    else:
                        curr = None
                        break
                return curr if curr is not None else default
            except Exception:
                return default

        actual_window_size = window_size if window_size is not None else int(g("gui.defaults.mlops.drift_window_size", 500))
        self._window: Deque[float] = deque(maxlen=actual_window_size)
        self._baseline_samples = baseline_samples if baseline_samples is not None else int(g("gui.defaults.mlops.drift_baseline_samples", 200))
        self._threshold_pct = threshold_pct if threshold_pct is not None else float(g("gui.defaults.mlops.drift_threshold_pct", 10.0))
        self._cooldown_sec = cooldown_sec if cooldown_sec is not None else float(g("gui.defaults.mlops.drift_cooldown_sec", 300.0))
        self._baseline_conf: Optional[float] = None
        self._lock = threading.Lock()
        self._callbacks: List[Callable[[DriftEvent], None]] = []
        self._last_drift_at: float = 0.0
        self._total_samples = 0
        self._drift_count = 0
        self._enabled = True
        logger.info(
            f"[DriftSentinel] 初始化: window={actual_window_size}, "
            f"threshold={self._threshold_pct}%, cooldown={self._cooldown_sec}s"
        )

    # ------------------------------------------------------------------
    # 注册回调
    # ------------------------------------------------------------------

    def on_drift(self, callback: Callable[[DriftEvent], None]) -> None:
        """注册漂移事件回调（可注册多个）。"""
        with self._lock:
            self._callbacks.append(callback)

    def start(self) -> None:
        self._enabled = True
        logger.info("[DriftSentinel] 已启动")

    def stop(self) -> None:
        self._enabled = False

    # ------------------------------------------------------------------
    # 数据接入
    # ------------------------------------------------------------------

    def record(self, conf: float) -> None:
        """记录单帧置信度（线程安全）。"""
        if not self._enabled:
            return
        with self._lock:
            self._window.append(conf)
            self._total_samples += 1
            self._check()

    def record_batch(self, confs: List[float]) -> None:
        """批量记录（一帧中多个检测框）。"""
        if not self._enabled or not confs:
            return
        avg = sum(confs) / len(confs)
        self.record(avg)

    # ------------------------------------------------------------------
    # 检测逻辑（在锁内调用）
    # ------------------------------------------------------------------

    def _check(self) -> None:
        n = len(self._window)

        # 基线建立
        if self._baseline_conf is None:
            if n >= self._baseline_samples:
                self._baseline_conf = sum(self._window) / n
                logger.info(
                    f"[DriftSentinel] 基线已建立: conf均值 = {self._baseline_conf:.4f}"
                )
            return

        # 滑动窗口均值
        current_conf = sum(self._window) / n
        drop_pct = (self._baseline_conf - current_conf) / self._baseline_conf * 100

        if drop_pct >= self._threshold_pct:
            now = time.time()
            if now - self._last_drift_at >= self._cooldown_sec:
                self._last_drift_at = now
                self._drift_count += 1
                event = DriftEvent(
                    triggered_at=now,
                    baseline_conf=self._baseline_conf,
                    current_conf=current_conf,
                    drop_pct=drop_pct,
                    sample_count=n,
                )
                logger.warning(
                    f"[DriftSentinel] ⚠ 检测到模型漂移! "
                    f"基线={self._baseline_conf:.3f} → "
                    f"当前={current_conf:.3f} (↓{drop_pct:.1f}%)"
                )
                for cb in self._callbacks:
                    # 引入异步子线程解耦分发，防止外部回调耗时造成推理主线程持锁阻塞或死锁
                    threading.Thread(
                        target=self._safe_run_callback,
                        args=(cb, event),
                        daemon=True,
                        name=f"drift-callback-{id(cb)}"
                    ).start()

    def _safe_run_callback(self, cb: Callable[[DriftEvent], None], event: DriftEvent) -> None:
        try:
            cb(event)
        except Exception as exc:
            logger.error(f"[DriftSentinel] 异步回调执行异常: {exc}")

    # ------------------------------------------------------------------
    # 查询接口
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        with self._lock:
            n = len(self._window)
            return {
                "baseline_conf":  self._baseline_conf,
                "current_conf":   (sum(self._window) / n) if n > 0 else None,
                "window_size":    n,
                "total_samples":  self._total_samples,
                "drift_count":    self._drift_count,
                "threshold_pct":  self._threshold_pct,
                "baseline_ready": self._baseline_conf is not None,
            }

    def reset_baseline(self) -> None:
        """强制重建基线（下次采样足够后自动建立）。"""
        with self._lock:
            self._baseline_conf = None
            self._window.clear()
            self._total_samples = 0
        logger.info("[DriftSentinel] 基线已重置")


__all__ = ["DriftSentinel", "DriftEvent"]
