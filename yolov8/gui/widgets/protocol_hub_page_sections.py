#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工业协议中心页面外壳与共享界面工具。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.protocol_hub_page_helpers import (
    _BG_PRIMARY,
    _BG_SURFACE,
    _BORDER,
    _CYAN,
    _TEXT_MUTED,
    _TEXT_PRIMARY,
)


def _setup_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())

    tabs = QTabWidget()
    tabs.setObjectName("PageTab")
    tabs.setStyleSheet(
        f"""
        QTabWidget::pane {{
            background: {_BG_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 8px;
        }}
        QTabBar::tab {{
            background: {_BG_PRIMARY};
            color: {_TEXT_MUTED};
            padding: 6px 18px;
            border: 1px solid {_BORDER};
            border-radius: 4px;
            margin-right: 4px;
            font-size: 11px;
        }}
        QTabBar::tab:selected {{
            background: {_BG_SURFACE};
            color: {_TEXT_PRIMARY};
            border-bottom: 2px solid {_CYAN};
        }}
        """
    )
    tabs.addTab(self._make_modbus_tab(), "Modbus-TCP")
    tabs.addTab(self._make_mqtt_tab(), "MQTT 总线")
    root.addWidget(tabs, 1)


def _make_header(self) -> QWidget:
    wrapper = QWidget()
    wrapper.setStyleSheet(
        f"""
        QWidget {{
            background: {_BG_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 10px;
        }}
        """
    )
    layout = QHBoxLayout(wrapper)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon = QLabel("IO")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setStyleSheet(
        "background: rgba(99,102,241,0.2); border-radius: 8px; font-size: 14px;"
        f" color: {_TEXT_PRIMARY}; font-weight: 700;"
    )
    layout.addWidget(icon)

    copy = QVBoxLayout()
    copy.setSpacing(2)
    title = QLabel("工业协议中心")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
    copy.addWidget(title)
    subtitle = QLabel(
        "面向 PLC、网关和告警联动的 Modbus-TCP 寄存器读写与 MQTT 发布订阅桥接。"
    )
    subtitle.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    copy.addWidget(subtitle)
    layout.addLayout(copy, 1)
    return wrapper


def _group_style(self) -> str:
    return f"""
        QGroupBox {{
            color: {_TEXT_MUTED};
            border: 1px solid {_BORDER};
            border-radius: 8px;
            margin-top: 6px;
            padding-top: 10px;
            padding-right: 12px;
            padding-bottom: 8px;
            padding-left: 12px;
            font-size: 10px;
            font-weight: bold;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 8px;
        }}
        QGroupBox QLabel {{
            color: {_TEXT_MUTED};
            font-size: 11px;
            background: transparent;
        }}
    """


def _apply_input_style(self, widget) -> None:
    widget.setStyleSheet(
        f"background: {_BG_PRIMARY}; border: 1px solid {_BORDER}; "
        f"border-radius: 5px; color: {_TEXT_PRIMARY}; font-size: 12px; padding: 2px 5px;"
    )


def _btn(self, text: str, color: str) -> QPushButton:
    button = QPushButton(text)
    apply_action_button_metrics(button)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    accent = QColor(color)
    subtle = f"rgba({accent.red()}, {accent.green()}, {accent.blue()}, 34)"
    hover = f"rgba({accent.red()}, {accent.green()}, {accent.blue()}, 51)"
    border = f"rgba({accent.red()}, {accent.green()}, {accent.blue()}, 85)"
    button.setStyleSheet(
        f"""
        QPushButton {{
            background: {subtle}; border: 1px solid {border};
            border-radius: 6px; color: {color};
            font-size: 11px; font-weight: 600; padding: 3px 10px;
        }}
        QPushButton:hover {{ background: {hover}; border: 1px solid {color}; }}
        """
    )
    return button


def install_protocol_hub_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._group_style = _group_style
    page_cls._apply_input_style = _apply_input_style
    page_cls._btn = _btn


__all__ = [
    "_apply_input_style",
    "_btn",
    "_group_style",
    "_make_header",
    "_setup_ui",
    "install_protocol_hub_page_sections",
]
