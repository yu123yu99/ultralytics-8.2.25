#!/usr/bin/env python3
"""Thread-safe confidence drift detection."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, Deque, List, Optional, Tuple

logger = logging.getLogger(__name__)
_now = time.time

_CONFIG_KEYS = {
    "window_size": "gui.defaults.mlops.drift_window_size",
    "baseline_samples": "gui.defaults.mlops.drift_baseline_samples",
    "threshold_pct": "gui.defaults.mlops.drift_threshold_pct",
    "cooldown_sec": "gui.defaults.mlops.drift_cooldown_sec",
}


def _load_config_value(key: str):
    """Read a required drift setting from the unified configuration layer."""
    try:
        from yolov8.utils.config import get_config

        config = get_config()
        value = config.get(_CONFIG_KEYS[key], None)
    except Exception as exc:
        raise RuntimeError(f"Unable to load drift setting {_CONFIG_KEYS[key]}: {exc}") from exc
    if value is None or value == "":
        raise KeyError(f"Missing required drift setting: {_CONFIG_KEYS[key]}")
    return value


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return normalized


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _confidence(value: float) -> float:
    normalized = _finite_float("confidence", value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError("confidence must be within [0, 1]")
    return normalized


@dataclass(frozen=True)
class DriftEvent:
    """Immutable description of one confidence drift event."""

    triggered_at: float
    baseline_conf: float
    current_conf: float
    drop_pct: float
    sample_count: int


class DriftSentinel:
    """Detect sustained confidence drops against an initial baseline."""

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
        window_size: Optional[int] = None,
        baseline_samples: Optional[int] = None,
        threshold_pct: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
    ) -> None:
        resolved_window_size = (
            _load_config_value("window_size") if window_size is None else window_size
        )
        resolved_baseline_samples = (
            _load_config_value("baseline_samples")
            if baseline_samples is None
            else baseline_samples
        )
        resolved_threshold = (
            _load_config_value("threshold_pct") if threshold_pct is None else threshold_pct
        )
        resolved_cooldown = (
            _load_config_value("cooldown_sec") if cooldown_sec is None else cooldown_sec
        )

        self._window_size = _positive_int("window_size", resolved_window_size)
        self._baseline_samples = _positive_int(
            "baseline_samples", resolved_baseline_samples
        )
        if self._baseline_samples > self._window_size:
            raise ValueError("baseline_samples cannot exceed window_size")

        self._threshold_pct = _finite_float("threshold_pct", resolved_threshold)
        if not 0.0 < self._threshold_pct <= 100.0:
            raise ValueError("threshold_pct must be within (0, 100]")
        self._cooldown_sec = _finite_float("cooldown_sec", resolved_cooldown)
        if self._cooldown_sec < 0.0:
            raise ValueError("cooldown_sec must be non-negative")

        self._window: Deque[float] = deque(maxlen=self._window_size)
        self._baseline_conf: Optional[float] = None
        self._lock = threading.Lock()
        self._callbacks: List[Callable[[DriftEvent], None]] = []
        self._last_drift_at = 0.0
        self._total_samples = 0
        self._drift_count = 0
        self._enabled = True
        logger.info(
            "[DriftSentinel] initialized: window=%d, baseline_samples=%d, "
            "threshold=%.3f%%, cooldown=%.3fs",
            self._window_size,
            self._baseline_samples,
            self._threshold_pct,
            self._cooldown_sec,
        )

    def on_drift(self, callback: Callable[[DriftEvent], None]) -> None:
        """Register a callback once."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def start(self) -> None:
        with self._lock:
            self._enabled = True
        logger.info("[DriftSentinel] started")

    def stop(self) -> None:
        with self._lock:
            self._enabled = False
        logger.info("[DriftSentinel] stopped")

    def record(self, conf: float) -> None:
        """Record one confidence sample."""
        normalized = _confidence(conf)
        event: Optional[DriftEvent] = None
        callbacks: Tuple[Callable[[DriftEvent], None], ...] = ()
        with self._lock:
            if not self._enabled:
                return
            self._window.append(normalized)
            self._total_samples += 1
            event = self._check()
            if event is not None:
                callbacks = tuple(self._callbacks)
        if event is not None:
            self._dispatch_event(event, callbacks)

    def record_batch(self, confs: List[float]) -> None:
        """Record the average confidence for one non-empty detection batch."""
        if not confs:
            return
        normalized = [_confidence(confidence) for confidence in confs]
        self.record(sum(normalized) / len(normalized))

    def _check(self) -> Optional[DriftEvent]:
        """Evaluate the current window. The caller must hold ``self._lock``."""
        sample_count = len(self._window)
        if self._baseline_conf is None:
            if sample_count >= self._baseline_samples:
                self._baseline_conf = sum(self._window) / sample_count
                logger.info(
                    "[DriftSentinel] baseline established: mean_confidence=%.4f",
                    self._baseline_conf,
                )
            return None

        current_conf = sum(self._window) / sample_count
        if self._baseline_conf == 0.0:
            return None
        drop_pct = (self._baseline_conf - current_conf) / self._baseline_conf * 100.0
        if drop_pct < self._threshold_pct:
            return None

        now = _now()
        if now - self._last_drift_at < self._cooldown_sec:
            return None

        self._last_drift_at = now
        self._drift_count += 1
        event = DriftEvent(
            triggered_at=now,
            baseline_conf=self._baseline_conf,
            current_conf=current_conf,
            drop_pct=drop_pct,
            sample_count=sample_count,
        )
        logger.warning(
            "[DriftSentinel] confidence drift detected: baseline=%.3f, "
            "current=%.3f, drop=%.1f%%",
            self._baseline_conf,
            current_conf,
            drop_pct,
        )
        return event

    def _dispatch_event(
        self,
        event: DriftEvent,
        callbacks: Tuple[Callable[[DriftEvent], None], ...],
    ) -> None:
        for callback in callbacks:
            try:
                threading.Thread(
                    target=self._safe_run_callback,
                    args=(callback, event),
                    daemon=True,
                    name=f"drift-callback-{id(callback)}",
                ).start()
            except Exception as exc:
                logger.error("[DriftSentinel] unable to start callback: %s", exc)

    def _safe_run_callback(
        self,
        callback: Callable[[DriftEvent], None],
        event: DriftEvent,
    ) -> None:
        try:
            callback(event)
        except Exception as exc:
            logger.error("[DriftSentinel] callback failed: %s", exc)

    def get_stats(self) -> dict:
        """Return a consistent state snapshot."""
        with self._lock:
            sample_count = len(self._window)
            return {
                "baseline_conf": self._baseline_conf,
                "current_conf": (
                    sum(self._window) / sample_count if sample_count > 0 else None
                ),
                "window_size": sample_count,
                "window_capacity": self._window_size,
                "baseline_samples": self._baseline_samples,
                "total_samples": self._total_samples,
                "drift_count": self._drift_count,
                "threshold_pct": self._threshold_pct,
                "cooldown_sec": self._cooldown_sec,
                "baseline_ready": self._baseline_conf is not None,
                "enabled": self._enabled,
            }

    def reset_baseline(self) -> None:
        """Clear the baseline and cooldown while retaining lifetime event count."""
        with self._lock:
            self._baseline_conf = None
            self._window.clear()
            self._total_samples = 0
            self._last_drift_at = 0.0
        logger.info("[DriftSentinel] baseline reset")


__all__ = ["DriftSentinel", "DriftEvent"]
