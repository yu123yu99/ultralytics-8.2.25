#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Industrial safety tab widgets extracted from IndustrialSafetyPage."""

from __future__ import annotations

from yolov8.gui.widgets.industrial_safety_common import (
    _BG_SURFACE,
    _BORDER,
    _SUCCESS,
    _TEXT_MUTED,
    _TEXT_PRIMARY,
)
from yolov8.gui.widgets.industrial_safety_model_encryption_tab import _ModelEncryptionTab
from yolov8.gui.widgets.industrial_safety_opcua_tab import _OPCUATab
from yolov8.gui.widgets.industrial_safety_thermal_tab import _ThermalWatchdogTab
from yolov8.gui.widgets.industrial_safety_twin_streamer_tab import _TwinStreamerTab
from yolov8.gui.widgets.industrial_safety_system_watchdog_tab import _SystemWatchdogTab

for _tab_cls in (_ThermalWatchdogTab, _ModelEncryptionTab, _OPCUATab, _TwinStreamerTab, _SystemWatchdogTab):
    _tab_cls.__module__ = __name__

__all__ = [
    "_BG_SURFACE",
    "_BORDER",
    "_SUCCESS",
    "_TEXT_MUTED",
    "_TEXT_PRIMARY",
    "_ThermalWatchdogTab",
    "_ModelEncryptionTab",
    "_OPCUATab",
    "_TwinStreamerTab",
    "_SystemWatchdogTab",
]
