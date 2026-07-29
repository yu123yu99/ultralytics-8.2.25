#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight runtime performance monitor used by compatibility flows."""

from __future__ import annotations

import time
import json
import logging
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import psutil

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None
    _TORCH_AVAILABLE = False


class PerformanceMonitor:
    """Collects basic timing and resource metrics for lightweight workflows."""

    def __init__(
        self, name: str = "default", logger: logging.Logger | None = None
    ) -> None:
        self.name = name
        self.logger = logger or logging.getLogger(__name__)
        self._active_operations: Dict[str, float] = {}
        self._metric_history: Dict[str, List[float]] = defaultdict(list)

    @contextmanager
    def measure(self, operation_name: str):
        """Measure an operation and record its duration even when it raises."""
        self.start_operation(operation_name)
        try:
            yield
        finally:
            self.end_operation(operation_name)

    def start_operation(self, operation_name: str) -> None:
        self._active_operations[operation_name] = time.perf_counter()

    def end_operation(self, operation_name: str) -> float:
        started_at = self._active_operations.pop(operation_name, None)
        if started_at is None:
            return 0.0
        duration_ms = (time.perf_counter() - started_at) * 1000.0
        self.record_metric(f"{operation_name}.duration_ms", duration_ms)
        if operation_name == "inference":
            self.record_metric("inference_time", duration_ms)
        return duration_ms

    def record_metric(self, metric_name: str, value: float) -> None:
        self._metric_history[metric_name].append(float(value))

    def get_metric_history(self, metric_name: str) -> List[float]:
        return list(self._metric_history.get(metric_name, []))

    def get_latest_metric(self, metric_name: str, default: float = 0.0) -> float:
        history = self._metric_history.get(metric_name)
        if not history:
            return default
        return history[-1]

    def get_current_stats(self) -> Dict[str, Any]:
        cpu_usage = psutil.cpu_percent(interval=0.0)
        memory_usage = psutil.virtual_memory().percent
        gpu_usage = 0.0

        if _TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            try:
                device_index = torch.cuda.current_device()
                allocated = torch.cuda.memory_allocated(device_index)
                total = torch.cuda.get_device_properties(device_index).total_memory
                if total:
                    gpu_usage = (allocated / total) * 100.0
            except Exception:
                gpu_usage = 0.0

        return {
            "cpu_usage": cpu_usage,
            "memory_usage": memory_usage,
            "gpu_usage": gpu_usage,
            "inference_time": self.get_latest_metric("inference_time", 0.0),
            "metrics": {
                name: values[-1]
                for name, values in self._metric_history.items()
                if values
            },
        }

    def get_summary(self) -> Dict[str, float | int | str]:
        durations = [
            duration
            for name, values in self._metric_history.items()
            if name.endswith(".duration_ms")
            for duration in values
        ]
        total_time_ms = sum(durations)
        total_operations = len(durations)
        return {
            "name": self.name,
            "total_operations": total_operations,
            "total_time_ms": total_time_ms,
            "avg_time_ms": total_time_ms / total_operations
            if total_operations
            else 0.0,
        }

    def print_summary(self) -> None:
        summary = self.get_summary()
        self.logger.info(
            "%s: operations=%d total=%.2fms average=%.2fms",
            summary["name"],
            summary["total_operations"],
            summary["total_time_ms"],
            summary["avg_time_ms"],
        )

    def save_report(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.get_summary(),
            "metrics": {
                name: list(values) for name, values in self._metric_history.items()
            },
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path


__all__ = ["PerformanceMonitor"]
