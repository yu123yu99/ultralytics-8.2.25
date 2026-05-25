#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Default shortcuts dialog backed by the in-memory shortcut customizer."""

from __future__ import annotations

from yolov8.gui.dialogs.shortcut_settings_dialog_enhanced import ShortcutSettingsDialogEnhanced
from yolov8.gui.utils.shortcut_customizer import shortcut_customizer


class ShortcutsDialog(ShortcutSettingsDialogEnhanced):
    def __init__(self, parent=None) -> None:
        super().__init__(shortcut_customizer, parent=parent)
        self.setWindowTitle("快捷键设置")


__all__ = ["ShortcutsDialog"]
