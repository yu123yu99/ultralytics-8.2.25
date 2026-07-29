#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-memory shortcut manager used by GUI compatibility dialogs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import ClassVar, Dict


class ShortcutCustomizer:
    """Stores shortcut mappings grouped by category."""

    DEFAULT_SHORTCUTS: ClassVar[Dict[str, Dict[str, str]]] = {
        "file": {"open_project": "Ctrl+O", "save_project": "Ctrl+S"},
        "detection": {"run_detection": "Ctrl+R", "stop_detection": "Ctrl+Shift+R"},
        "view": {"zoom_in": "Ctrl++", "zoom_out": "Ctrl+-"},
        "training": {"start_training": "F5", "stop_training": "Shift+F5"},
        "tools": {"open_command_panel": "Ctrl+P"},
        "system": {"open_settings": "Ctrl+,", "quit_app": "Ctrl+Q"},
    }

    ACTION_NAMES: ClassVar[Dict[str, str]] = {
        "open_project": "Open Project",
        "save_project": "Save Project",
        "run_detection": "Run Detection",
        "stop_detection": "Stop Detection",
        "zoom_in": "Zoom In",
        "zoom_out": "Zoom Out",
        "start_training": "Start Training",
        "stop_training": "Stop Training",
        "open_command_panel": "Command Panel",
        "open_settings": "Open Settings",
        "quit_app": "Quit",
    }

    def __init__(self) -> None:
        self._shortcuts = deepcopy(self.DEFAULT_SHORTCUTS)

    def get_shortcuts_by_category(self) -> Dict[str, Dict[str, str]]:
        return deepcopy(self._shortcuts)

    def get_action_name(self, action_id: str) -> str:
        return self.ACTION_NAMES.get(action_id, action_id)

    def reset_to_default(self) -> None:
        self._shortcuts = deepcopy(self.DEFAULT_SHORTCUTS)

    def import_shortcuts(self, file_path: str) -> None:
        data = json.loads(Path(file_path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            self._shortcuts = {key: dict(value) for key, value in data.items() if isinstance(value, dict)}

    def export_shortcuts(self, file_path: str) -> None:
        Path(file_path).write_text(
            json.dumps(self._shortcuts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


shortcut_customizer = ShortcutCustomizer()

__all__ = ["ShortcutCustomizer", "shortcut_customizer"]
