#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/gui/widgets/industrial_safety_page.py — 工业安全控制中心
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget

from yolov8.gui.widgets.industrial_safety_tabs import (
    _BG_SURFACE,
    _BORDER,
    _SUCCESS,
    _TEXT_MUTED,
    _TEXT_PRIMARY,
    _ModelEncryptionTab,
    _OPCUATab,
    _ThermalWatchdogTab,
    _TwinStreamerTab,
    _SystemWatchdogTab,
)


class IndustrialSafetyPage(QWidget):
    """工业安全控制中心，负责装配工业安全相关功能页。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        header = QWidget()
        header.setStyleSheet(
            f"background: {_BG_SURFACE}; border: 1px solid {_BORDER}; border-radius: 10px;"
        )
        hh = QHBoxLayout(header)
        hh.setContentsMargins(16, 10, 16, 10)

        icon = QLabel("🏭")
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(
            "background: rgba(16,185,129,0.2); border-radius: 8px; font-size: 18px;"
        )
        hh.addWidget(icon)

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("工业安全控制中心")
        title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
        sub = QLabel(
            "系统级守护看门狗 · 在线相机自校准 · 热管控看门狗 · 模型资产加密 · OPC-UA 工业协议 · 3D 数字孪生推流"
        )
        sub.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
        col.addWidget(title)
        col.addWidget(sub)
        hh.addLayout(col, 1)
        root.addWidget(header)

        tabs = QTabWidget()
        tabs.setObjectName("IndustrialSafetyTabs")
        tabs.setStyleSheet(
            f"""
            QTabWidget::pane {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 8px;
            }}
            QTabBar::tab {{
                background: #0A0E1A;
                color: {_TEXT_MUTED};
                padding: 7px 20px;
                border: 1px solid {_BORDER};
                border-radius: 4px;
                margin-right: 4px;
                font-size: 12px;
                font-weight: 600;
            }}
            QTabBar::tab:selected {{
                background: {_BG_SURFACE};
                color: {_TEXT_PRIMARY};
                border-bottom: 2px solid {_SUCCESS};
            }}
            QTabBar::tab:hover {{ color: {_TEXT_PRIMARY}; }}
        """
        )
        tabs.addTab(_SystemWatchdogTab(), "🛡️  容灾守护与校准")
        tabs.addTab(_ThermalWatchdogTab(), "🌡️  热管控看门狗")
        tabs.addTab(_ModelEncryptionTab(), "🔒  模型资产加密")
        tabs.addTab(_OPCUATab(), "⚙️  OPC-UA 工业协议")
        tabs.addTab(_TwinStreamerTab(), "🌐  3D 数字孪生推流")
        root.addWidget(tabs, 1)


__all__ = ["IndustrialSafetyPage"]
