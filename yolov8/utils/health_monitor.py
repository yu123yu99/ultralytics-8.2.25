#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility monitor built on top of the consolidated system health service."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

from yolov8.utils.system.system_health import SystemHealthService, get_monitor_thread_class


@dataclass
class HealthStatus:
    cpu_percent: float
    memory_percent: float
    gpu_percent: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_healthy(self) -> bool:
        return not self.errors


class HealthMonitor:
    """Lightweight polling monitor that preserves the legacy callback API."""

    def __init__(
        self,
        *,
        check_interval: float = 5.0,
        cpu_threshold: float = 90.0,
        memory_threshold: float = 85.0,
        enable_auto_recovery: bool = False,
    ) -> None:
        self._check_interval = max(float(check_interval), 0.1)
        self._cpu_threshold = float(cpu_threshold)
        self._memory_threshold = float(memory_threshold)
        self._enable_auto_recovery = bool(enable_auto_recovery)
        self._service = SystemHealthService()
        self._warning_callbacks: list[Callable[[HealthStatus], None]] = []
        self._error_callbacks: list[Callable[[HealthStatus], None]] = []
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._stats = {"total_checks": 0, "warning_count": 0, "error_count": 0}

    def add_warning_callback(self, callback: Callable[[HealthStatus], None]) -> None:
        self._warning_callbacks.append(callback)

    def add_error_callback(self, callback: Callable[[HealthStatus], None]) -> None:
        self._error_callbacks.append(callback)

    def check_health(self) -> HealthStatus:
        stats = self._service.get_resource_stats()
        warnings: list[str] = []
        errors: list[str] = []

        cpu_percent = float(stats.get("cpu", 0.0))
        memory_percent = float(stats.get("ram", 0.0))
        gpu_percent = float(stats.get("gpu", {}).get("load", 0.0)) if stats.get("gpu", {}).get("active") else 0.0

        if cpu_percent >= self._cpu_threshold:
            warnings.append(f"CPU usage is high: {cpu_percent:.1f}%")
        if memory_percent >= self._memory_threshold:
            errors.append(f"Memory usage is high: {memory_percent:.1f}%")

        status = HealthStatus(
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
            gpu_percent=gpu_percent,
            warnings=warnings,
            errors=errors,
        )

        self._stats["total_checks"] += 1
        if warnings:
            self._stats["warning_count"] += 1
            for callback in self._warning_callbacks:
                callback(status)
        if errors:
            self._stats["error_count"] += 1
            for callback in self._error_callbacks:
                callback(status)
        return status

    def start_monitoring(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._monitor_loop, daemon=True)
        self._worker.start()

    def stop_monitoring(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=self._check_interval * 2)

    def get_statistics(self) -> dict[str, int]:
        return dict(self._stats)

    def get_health_report(self) -> str:
        return (
            f"checks={self._stats['total_checks']}, "
            f"warnings={self._stats['warning_count']}, "
            f"errors={self._stats['error_count']}, "
            f"auto_recovery={'on' if self._enable_auto_recovery else 'off'}"
        )

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            self.check_health()
            if self._stop_event.wait(self._check_interval):
                break


def create_health_monitor(
    *,
    check_interval: float = 5.0,
    cpu_threshold: float = 90.0,
    memory_threshold: float = 85.0,
    enable_auto_recovery: bool = False,
) -> HealthMonitor:
    return HealthMonitor(
        check_interval=check_interval,
        cpu_threshold=cpu_threshold,
        memory_threshold=memory_threshold,
        enable_auto_recovery=enable_auto_recovery,
    )


__all__ = [
    "HealthMonitor",
    "HealthStatus",
    "SystemHealthService",
    "create_health_monitor",
    "get_monitor_thread_class",
]
