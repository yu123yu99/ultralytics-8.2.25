"""Shared imports, palette, and widget helpers for industrial safety tabs."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal, QThread
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QTabWidget, QFormLayout, QLineEdit, QSpinBox,
    QComboBox, QTextEdit, QGroupBox, QCheckBox, QDoubleSpinBox,
    QProgressBar, QFileDialog, QSplitter, QSizePolicy,
    QMessageBox, QSlider,
)

logger = logging.getLogger(__name__)

_BG_PRIMARY   = "#0A0E1A"
_BG_CARD      = "#0F1629"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"
_SUCCESS      = "#10B981"
_WARN         = "#F59E0B"
_ERROR        = "#EF4444"
_ORANGE       = "#F97316"
_INDIGO       = "#6366F1"
_PURPLE       = "#8B5CF6"
_ROSE         = "#F43F5E"


def _group_style() -> str:
    return (
        f"QGroupBox {{ color: {_TEXT_MUTED}; border: 1px solid {_BORDER}; "
        f"border-radius: 8px; margin-top: 6px; padding: 10px 12px 8px 12px; "
        f"font-size: 10px; font-weight: bold; }}"
        f"QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}"
        f"QLabel {{ color: {_TEXT_MUTED}; font-size: 11px; background: transparent; }}"
    )

def _apply_input(w) -> None:
    w.setStyleSheet(
        f"background: {_BG_PRIMARY}; border: 1px solid {_BORDER}; "
        f"border-radius: 5px; color: {_TEXT_PRIMARY}; font-size: 12px; padding: 2px 5px;"
    )

def _btn(text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setMinimumHeight(28)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(f"""
        QPushButton {{
            background: {color}22; border: 1px solid {color}55;
            border-radius: 6px; color: {color};
            font-size: 11px; font-weight: 600; padding: 3px 12px;
        }}
        QPushButton:hover {{ background: {color}33; border: 1px solid {color}; }}
    """)
    return btn

def _dspin(lo: float, hi: float, val: float, suffix: str = "") -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi); w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    _apply_input(w)
    return w

def _stat_label(title: str, value: str, unit: str, color: str) -> QWidget:
    """创建一个标题 + 大字数值 + 单位的统计卡片 Widget。"""
    frame = QFrame()
    frame.setStyleSheet(
        f"QFrame {{ background: {_BG_CARD}; border: 1px solid {_BORDER}; "
        f"border-radius: 8px; padding: 8px 12px; }}"
    )
    fl = QVBoxLayout(frame)
    fl.setSpacing(2)
    fl.setContentsMargins(8, 6, 8, 6)
    tl = QLabel(title)
    tl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    vl = QLabel(value)
    vl.setObjectName("value")
    vl.setStyleSheet(f"color: {color}; font-size: 22px; font-weight: 700;")
    ul = QLabel(unit)
    ul.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px;")
    fl.addWidget(tl); fl.addWidget(vl); fl.addWidget(ul)
    return frame

def _vline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.VLine)
    f.setStyleSheet(f"color: {_BORDER};")
    f.setFixedWidth(1)
    return f

def _path_input(placeholder: str) -> QLineEdit:
    w = QLineEdit()
    w.setPlaceholderText(placeholder)
    _apply_input(w)
    return w

def _log_style() -> str:
    return (
        f"QTextEdit {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER}; "
        f"border-radius: 6px; color: {_TEXT_PRIMARY}; "
        f"font-size: 11px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; }}"
    )

def _ts() -> str:
    import datetime
    return datetime.datetime.now().strftime("%H:%M:%S")


__all__ = [
    'json',
    'logging',
    'os',
    'time',
    'Optional',
    'Qt',
    'QTimer',
    'Signal',
    'QThread',
    'QWidget',
    'QVBoxLayout',
    'QHBoxLayout',
    'QLabel',
    'QPushButton',
    'QFrame',
    'QTabWidget',
    'QFormLayout',
    'QLineEdit',
    'QSpinBox',
    'QComboBox',
    'QTextEdit',
    'QGroupBox',
    'QCheckBox',
    'QDoubleSpinBox',
    'QProgressBar',
    'QFileDialog',
    'QSplitter',
    'QSizePolicy',
    'QMessageBox',
    'QSlider',
    'logger',
    '_BG_PRIMARY',
    '_BG_CARD',
    '_BG_SURFACE',
    '_BORDER',
    '_CYAN',
    '_TEXT_PRIMARY',
    '_TEXT_MUTED',
    '_TEXT_DIM',
    '_SUCCESS',
    '_WARN',
    '_ERROR',
    '_ORANGE',
    '_INDIGO',
    '_PURPLE',
    '_ROSE',
    '_group_style',
    '_apply_input',
    '_btn',
    '_dspin',
    '_stat_label',
    '_vline',
    '_path_input',
    '_log_style',
    '_ts',
]
