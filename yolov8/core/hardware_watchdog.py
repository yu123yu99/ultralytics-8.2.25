# -*- coding: utf-8 -*-
"""Compatibility shim for relocated hardware_watchdog module."""

from yolov8.apps.hardware_watchdog import (
    HardwareWatchdog,
    ModelSizeHint,
    ThermalState,
    WatchdogConfig,
    WatchdogStatus,
)

__all__ = [
    "HardwareWatchdog",
    "WatchdogConfig",
    "WatchdogStatus",
    "ThermalState",
    "ModelSizeHint",
]
