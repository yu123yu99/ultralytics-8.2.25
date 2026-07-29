#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper widgets extracted from MarketPage."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QStyle, QVBoxLayout

from yolov8.gui.widgets.market_theme import MarketTheme, get_market_theme


class _ElidedLabel(QLabel):
    """Single-line label that keeps card width stable."""

    def __init__(self, text: str = "", parent=None) -> None:
        self._full_text = str(text)
        super().__init__(parent)
        self.setToolTip(self._full_text)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def resizeEvent(self, event) -> None:
        self._refresh_text()
        super().resizeEvent(event)

    def _refresh_text(self) -> None:
        elided = self.fontMetrics().elidedText(
            self._full_text,
            Qt.TextElideMode.ElideRight,
            max(self.width(), 0),
        )
        QLabel.setText(self, elided)


class _PluginCard(QFrame):
    """单个插件的可视化卡片控件。"""

    clicked = Signal(dict)

    def __init__(
        self,
        plugin: dict,
        parent=None,
        *,
        theme: MarketTheme | None = None,
    ) -> None:
        super().__init__(parent)
        self._plugin = plugin
        self._theme = theme or get_market_theme()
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

        color = self._plugin.get("color", self._theme.accent)
        icon_background = self._theme.rgba(color, self._theme.tint_opacity)
        icon_border = self._theme.rgba(color, self._theme.border_opacity)
        icon_lbl = QLabel()
        icon_lbl.setFixedSize(40, 40)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        standard_icon = self._plugin.get("standard_icon")
        if standard_icon:
            pixmap = getattr(QStyle.StandardPixmap, standard_icon)
            icon_lbl.setPixmap(self.style().standardIcon(pixmap).pixmap(20, 20))
        else:
            icon_lbl.setText(self._plugin.get("icon", "PLG"))
        icon_lbl.setStyleSheet(
            f"""
            background: {icon_background};
            border-radius: 8px;
            font-size: 11px;
            font-weight: 700;
            border: 1px solid {icon_border};
        """
        )
        layout.addWidget(icon_lbl)

        col = QVBoxLayout()
        col.setSpacing(2)
        name_row = QHBoxLayout()
        name_lbl = QLabel(self._plugin["name"])
        name_lbl.setStyleSheet(
            f"color: {self._theme.primary_text}; font-size: 13px; font-weight: 600;"
        )
        name_row.addWidget(name_lbl)
        ver = QLabel(f"v{self._plugin['version']}")
        ver.setStyleSheet(f"color: {self._theme.dim_text}; font-size: 10px;")
        name_row.addWidget(ver)
        name_row.addStretch()
        col.addLayout(name_row)
        desc = _ElidedLabel(self._plugin["description"].split("\n")[0])
        desc.setStyleSheet(f"color: {self._theme.muted_text}; font-size: 11px;")
        col.addWidget(desc)
        cat = QLabel(f"分类: {self._plugin['category']}")
        cat.setStyleSheet(f"color: {self._theme.dim_text}; font-size: 10px;")
        col.addWidget(cat)
        layout.addLayout(col, 1)

        self._status_lbl = QLabel()
        self._status_lbl.setMinimumWidth(68)
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._status_lbl)
        self.set_status(self._plugin.get("status", "stopped"))

    def _refresh_style(self) -> None:
        color = self._plugin.get("color", self._theme.accent)
        if self._is_selected:
            selected_background = self._theme.rgba(color, self._theme.subtle_opacity)
            selected_border = self._theme.rgba(
                color,
                self._theme.selected_border_opacity,
            )
            self.setStyleSheet(
                f"""
                QFrame#PluginCard {{
                    background: {selected_background};
                    border: 1px solid {selected_border};
                    border-radius: 8px;
                }}
            """
            )
        else:
            hover_border = self._theme.rgba(color, self._theme.border_opacity)
            self.setStyleSheet(
                f"""
                QFrame#PluginCard {{
                    background: {self._theme.surface};
                    border: 1px solid {self._theme.border};
                    border-radius: 8px;
                }}
                QFrame#PluginCard:hover {{
                    background: {self._theme.hover};
                    border: 1px solid {hover_border};
                }}
            """
            )

    def set_selected(self, selected: bool) -> None:
        self._is_selected = selected
        self._refresh_style()

    def set_status(self, status: str | bool) -> None:
        if isinstance(status, bool):
            status = "running" if status else "stopped"
        presentations = {
            "stopped": ("● 未运行", self._theme.muted_text),
            "starting": ("● 启动中", self._theme.warning),
            "running": ("● 运行中", self._theme.success),
            "stopping": ("● 停止中", self._theme.warning),
            "error": ("● 异常", self._theme.error),
            "managed": ("● 专页管理", self._theme.managed),
        }
        normalized = status if status in presentations else "error"
        self._plugin["status"] = normalized
        label, color = presentations[normalized]
        self._status_lbl.setText(label)
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 11px;")

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(self._plugin)
        super().mousePressEvent(event)


__all__ = ["_PluginCard"]
