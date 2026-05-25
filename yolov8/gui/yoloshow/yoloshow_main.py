#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility entrypoint for the legacy YOLOSHOW launcher."""

from yolov8.gui.main import main
from yolov8.gui.main_window.window import MainWindow


def create_window():
    """Build the current main window through the historical YOLOSHOW name."""
    return MainWindow()


__all__ = ["MainWindow", "create_window", "main"]
