#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collapsible TrainPage section widget."""

from __future__ import annotations

from yolov8.gui.widgets.train_page_helpers_common import (
    QEasingCurve,
    QHBoxLayout,
    QPropertyAnimation,
    QToolButton,
    QVBoxLayout,
    QWidget,
    Qt,
)

class _CollapsibleSection(QWidget):
    """带动画的可折叠 Section 容器。"""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._collapsed = True

        # 标题行
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)

        self._toggle_btn = QToolButton()
        self._toggle_btn.setText(title)
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setChecked(False)
        self._toggle_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle_btn.setArrowType(Qt.ArrowType.RightArrow)
        self._toggle_btn.setObjectName("TrainSectionToggleBtn")
        self._toggle_btn.toggled.connect(self._on_toggle)
        hdr.addWidget(self._toggle_btn)
        hdr.addStretch()

        # 内容区域（初始高度为 0）
        self._content = QWidget()
        self._content.setMaximumHeight(0)
        self._content.setMinimumHeight(0)
        self._content.setObjectName("TrainSectionContent")

        # 动画
        self._anim = QPropertyAnimation(self._content, b"maximumHeight")
        self._anim.setDuration(200)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        root.addLayout(hdr)
        root.addWidget(self._content)

        self._inner_layout = QVBoxLayout(self._content)
        self._inner_layout.setContentsMargins(10, 8, 10, 8)
        self._inner_layout.setSpacing(6)

    def add_widget(self, w: QWidget) -> None:
        self._inner_layout.addWidget(w)

    def add_layout(self, layout) -> None:
        self._inner_layout.addLayout(layout)

    def _on_toggle(self, checked: bool):
        self._toggle_btn.setArrowType(
            Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
        )
        if checked:
            # 展开：让内容先测量自然高度
            self._content.setMaximumHeight(16777215)
            natural_h = self._content.sizeHint().height()
            self._content.setMaximumHeight(0)
            self._anim.setStartValue(0)
            self._anim.setEndValue(natural_h)
        else:
            self._anim.setStartValue(self._content.height())
            self._anim.setEndValue(0)
        self._anim.start()


__all__ = ["_CollapsibleSection"]
