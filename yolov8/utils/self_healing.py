#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility shim for legacy self-healing imports."""

from yolov8.core.experimental.self_healing.self_healing import (
    SelfHealingManager,
    self_healing_manager,
)

__all__ = ["SelfHealingManager", "self_healing_manager"]
