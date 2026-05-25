#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility base window for legacy YOLOSHOW imports."""

from yolov8.gui.main_window.window import MainWindow


class YOLOSHOWBase(MainWindow):
    """Backwards-compatible alias for the modern main window."""

    pass


__all__ = ["YOLOSHOWBase"]
