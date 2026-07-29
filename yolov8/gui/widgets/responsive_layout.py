#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Responsive Qt layouts shared by dense operational pages."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QLayout, QLayoutItem, QSplitter, QWidget


class ResponsiveFlowLayout(QLayout):
    """Lay out controls left-to-right and wrap complete controls to new rows."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        horizontal_spacing: int = 8,
        vertical_spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._horizontal_spacing = max(0, int(horizontal_spacing))
        self._vertical_spacing = max(0, int(vertical_spacing))
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def addWidget(self, widget: QWidget, *_box_layout_args) -> None:  # noqa: N802 - Qt API
        """Accept legacy QBoxLayout stretch/alignment arguments during migration."""
        super().addWidget(widget)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802 - Qt API
        return Qt.Orientations()

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._do_layout(QRect(0, 0, max(0, width), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(),
            margins.top(),
            -margins.right(),
            -margins.bottom(),
        )
        x = effective.x()
        y = effective.y()
        line_height = 0

        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            item_size = item.sizeHint().expandedTo(item.minimumSize())
            next_x = x + item_size.width() + self._horizontal_spacing
            if line_height and next_x - self._horizontal_spacing > effective.right() + 1:
                x = effective.x()
                y += line_height + self._vertical_spacing
                next_x = x + item_size.width() + self._horizontal_spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), item_size))
            x = next_x
            line_height = max(line_height, item_size.height())

        return y + line_height - rect.y() + margins.bottom()


class ResponsiveSplitter(QSplitter):
    """Stack panels when their combined readable widths no longer fit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        size = super().minimumSizeHint()
        child_widths = self._child_minimum_widths()
        if child_widths:
            size.setWidth(max(child_widths))
        return size

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API
        required_width = sum(self._child_minimum_widths())
        if self.count() > 1:
            required_width += self.handleWidth() * (self.count() - 1)
        orientation = (
            Qt.Orientation.Horizontal
            if event.size().width() > required_width
            else Qt.Orientation.Vertical
        )
        if self.orientation() != orientation:
            self.setOrientation(orientation)
        super().resizeEvent(event)

    def _child_minimum_widths(self) -> list[int]:
        return [
            max(self.widget(index).minimumWidth(), self.widget(index).minimumSizeHint().width())
            for index in range(self.count())
        ]


__all__ = ["ResponsiveFlowLayout", "ResponsiveSplitter"]
