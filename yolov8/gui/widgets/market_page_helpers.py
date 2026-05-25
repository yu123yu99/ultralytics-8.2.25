#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper widgets extracted from MarketPage."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout

_BG_SURFACE = "#131B2E"
_BG_CARD = "#0F1629"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"


class _PluginCard(QFrame):
    """单个插件的可视化卡片控件。"""

    clicked = Signal(dict)

    def __init__(self, plugin: dict, parent=None) -> None:
        super().__init__(parent)
        self._plugin = plugin
        self._is_selected = False
        self.setObjectName("PluginCard")
        self.setFixedHeight(88)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._build_ui()
        self._refresh_style()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        color = self._plugin.get("color", _CYAN)
        icon_lbl = QLabel(self._plugin.get("icon", "●"))
        icon_lbl.setFixedSize(40, 40)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            f"""
            background: {color}22;
            border-radius: 8px;
            font-size: 20px;
            border: 1px solid {color}44;
        """
        )
        layout.addWidget(icon_lbl)

        col = QVBoxLayout()
        col.setSpacing(2)
        name_row = QHBoxLayout()
        name_lbl = QLabel(self._plugin["name"])
        name_lbl.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
        )
        name_row.addWidget(name_lbl)
        ver = QLabel(f"v{self._plugin['version']}")
        ver.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px;")
        name_row.addWidget(ver)
        name_row.addStretch()
        col.addLayout(name_row)
        desc = QLabel(self._plugin["description"].split("\n")[0])
        desc.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
        col.addWidget(desc)
        cat = QLabel(f"分类: {self._plugin['category']}")
        cat.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px;")
        col.addWidget(cat)
        layout.addLayout(col, 1)

        self._status_lbl = QLabel("● 未运行")
        self._status_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self._status_lbl)

    def _refresh_style(self) -> None:
        color = self._plugin.get("color", _CYAN)
        if self._is_selected:
            self.setStyleSheet(
                f"""
                QFrame#PluginCard {{
                    background: {color}15;
                    border: 1px solid {color}88;
                    border-radius: 10px;
                }}
            """
            )
        else:
            self.setStyleSheet(
                f"""
                QFrame#PluginCard {{
                    background: {_BG_SURFACE};
                    border: 1px solid {_BORDER};
                    border-radius: 10px;
                }}
                QFrame#PluginCard:hover {{
                    background: {_BG_CARD};
                    border: 1px solid {color}44;
                }}
            """
            )

    def set_selected(self, selected: bool) -> None:
        self._is_selected = selected
        self._refresh_style()

    def set_status(self, running: bool) -> None:
        self._plugin["status"] = "running" if running else "stopped"
        color = _SUCCESS if running else _TEXT_MUTED
        label = "● 运行中" if running else "● 未运行"
        self._status_lbl.setText(label)
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 11px;")

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(self._plugin)
        super().mousePressEvent(event)


__all__ = ["_PluginCard"]
