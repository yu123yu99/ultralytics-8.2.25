#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/gui/widgets/industrial_safety_page.py — 工业安全控制中心
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.industrial_safety_tabs import (
    _ModelEncryptionTab,
    _OPCUATab,
    _SystemWatchdogTab,
    _ThermalWatchdogTab,
    _TwinStreamerTab,
)


class IndustrialSafetyPage(QWidget):
    """工业安全控制中心，负责装配工业安全相关功能页。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("IndustrialSafetyPage")
        self._setup_ui()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        header = QFrame()
        header.setObjectName("IndustrialSafetyHeader")
        hh = QHBoxLayout(header)
        hh.setContentsMargins(16, 10, 16, 10)

        icon = QLabel("安")
        icon.setObjectName("IndustrialSafetyHeaderIcon")
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hh.addWidget(icon)

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("工业安全控制中心")
        title.setObjectName("IndustrialSafetyHeaderTitle")
        sub = QLabel(
            "系统级守护看门狗 · 在线相机自校准 · 热管控看门狗 · 模型资产加密 · OPC-UA 工业协议 · 3D 数字孪生推流"
        )
        sub.setWordWrap(True)
        sub.setObjectName("IndustrialSafetyHeaderSubtitle")
        col.addWidget(title)
        col.addWidget(sub)
        hh.addLayout(col, 1)
        root.addWidget(header)

        tabs = QTabWidget()
        tabs.setObjectName("IndustrialSafetyTabs")
        tabs.setMinimumWidth(0)
        tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        tabs.addTab(_SystemWatchdogTab(), "容灾守护与校准")
        tabs.addTab(_ThermalWatchdogTab(), "热管控看门狗")
        tabs.addTab(_ModelEncryptionTab(), "模型资产加密")
        tabs.addTab(_OPCUATab(), "OPC-UA 工业协议")
        tabs.addTab(_TwinStreamerTab(), "3D 数字孪生推流")
        root.addWidget(tabs, 1)


__all__ = ["IndustrialSafetyPage"]
