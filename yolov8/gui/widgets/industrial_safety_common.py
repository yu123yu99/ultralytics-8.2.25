"""Theme-aware widget helpers shared by industrial safety tabs."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

_ACCENT = "accent"
_SUCCESS = "success"
_WARN = "warning"
_ERROR = "error"
_ORANGE = "orange"
_INDIGO = "indigo"
_ROSE = "rose"
_NEUTRAL = "neutral"


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _set_status_role(widget: QWidget, role: str) -> None:
    """Set a semantic QSS role and refresh the widget after live changes."""
    if widget.property("statusRole") == role:
        return
    widget.setProperty("statusRole", role)
    _repolish(widget)


def _style_group(widget: QWidget) -> None:
    widget.setObjectName("IndustrialSafetyGroup")


def _style_log(widget: QTextEdit) -> None:
    widget.setObjectName("IndustrialSafetyLog")


def _style_splitter(widget: QWidget) -> None:
    widget.setObjectName("IndustrialSafetySplitter")


def _apply_input(widget: QWidget) -> None:
    widget.setProperty("industrialSafetyInput", True)


def _btn(text: str, role: str) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("IndustrialSafetyButton")
    button.setProperty("statusRole", role)
    button.setMinimumHeight(32)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def _dspin(lo: float, hi: float, val: float, suffix: str = "") -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(lo, hi)
    widget.setValue(val)
    if suffix:
        widget.setSuffix(suffix)
    _apply_input(widget)
    return widget


def _stat_label(title: str, value: str, unit: str, role: str) -> QWidget:
    """Create a compact, theme-aware status card."""
    frame = QFrame()
    frame.setObjectName("IndustrialSafetyStatCard")
    layout = QVBoxLayout(frame)
    layout.setSpacing(2)
    layout.setContentsMargins(8, 6, 8, 6)

    title_label = QLabel(title)
    title_label.setObjectName("IndustrialSafetyStatTitle")
    value_label = QLabel(value)
    value_label.setObjectName("value")
    value_label.setProperty("statusRole", role)
    unit_label = QLabel(unit)
    unit_label.setObjectName("IndustrialSafetyStatUnit")

    layout.addWidget(title_label)
    layout.addWidget(value_label)
    layout.addWidget(unit_label)
    return frame


def _path_input(placeholder: str) -> QLineEdit:
    widget = QLineEdit()
    widget.setPlaceholderText(placeholder)
    _apply_input(widget)
    return widget


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


__all__ = [
    "_ACCENT",
    "_ERROR",
    "_INDIGO",
    "_NEUTRAL",
    "_ORANGE",
    "_ROSE",
    "_SUCCESS",
    "_WARN",
    "_apply_input",
    "_btn",
    "_dspin",
    "_path_input",
    "_set_status_role",
    "_stat_label",
    "_style_group",
    "_style_log",
    "_style_splitter",
    "_ts",
]
