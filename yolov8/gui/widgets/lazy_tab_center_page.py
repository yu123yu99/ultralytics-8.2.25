#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared lazy tab container for GUI center pages."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import logging
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.ui_components import (
    card_frame,
    error_state_widget,
    loading_state_widget,
    muted_label,
    overview_card_button,
    section_title,
)


TabDefinition = tuple[str, str, str, str]
SummaryDefinition = tuple[str, str, str]
logger = logging.getLogger(__name__)


class LazyTabCenterPage(QWidget):
    """Base page that groups existing heavy pages behind lazy-loaded tabs."""

    TITLE = ""
    SUBTITLE = ""
    TAB_DEFS: tuple[TabDefinition, ...] = ()
    CONTEXT_KEYS: tuple[str, ...] = ("target_tab", "page_id")
    SUMMARY_ITEMS: tuple[SummaryDefinition, ...] = ()
    SHOW_OVERVIEW = True
    RECENT_LIMIT = 4

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tabs = QTabWidget(self)
        self._loaded_pages: dict[str, QWidget] = {}
        self._factories: dict[str, Callable[[], QWidget]] = {}
        self._recent_tab_ids: list[str] = []
        self._recent_lbl: QLabel | None = None
        self._status_value_labels: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title = QLabel(self.TITLE)
        title.setObjectName("PageTitle")
        root.addWidget(title)

        if self.SUBTITLE:
            root.addWidget(muted_label(self.SUBTITLE, word_wrap=True, parent=self))

        if self.SHOW_OVERVIEW:
            overview_page = self._build_overview_page()
            self._tabs.addTab(self._wrap_tab_page(overview_page), "\u6982\u89c8")

        for tab_id, label, module_path, class_name in self.TAB_DEFS:
            self._factories[tab_id] = self._make_factory(module_path, class_name)
            self._tabs.addTab(self._placeholder(label), label)
        self._tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self._tabs, 1)

        if not self.SHOW_OVERVIEW:
            self._load_tab(0)

    def _make_factory(self, module_path: str, class_name: str) -> Callable[[], QWidget]:
        def factory() -> QWidget:
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            return cls(**self._page_kwargs())

        return factory

    def _page_kwargs(self) -> dict[str, Any]:
        return {"parent": self}

    def _placeholder(self, label: str) -> QWidget:
        return loading_state_widget(
            f"{label} \u5c06\u5728\u9996\u6b21\u6253\u5f00\u65f6\u52a0\u8f7d",
            parent=self,
        )

    def _build_overview_page(self) -> QWidget:
        page = QWidget(self)
        root = QVBoxLayout(page)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        root.addWidget(section_title("\u5de5\u4f5c\u53f0\u6982\u89c8", parent=page))
        root.addWidget(
            muted_label(
                "\u9009\u62e9\u4e0b\u9762\u7684\u5feb\u6377\u5165\u53e3\u8fdb\u5165\u5177\u4f53\u529f\u80fd\uff1b"
                "\u6700\u8fd1\u4f7f\u7528\u4f1a\u5728\u4f60\u6253\u5f00\u5b50\u529f\u80fd\u540e\u81ea\u52a8\u66f4\u65b0\u3002",
                word_wrap=True,
                parent=page,
            )
        )

        self._build_status_summary(root, page)

        self._recent_lbl = muted_label("", parent=page)
        root.addWidget(self._recent_lbl)
        self._refresh_recent_label()

        root.addWidget(section_title("\u5feb\u6377\u5165\u53e3", parent=page))
        grid = QGridLayout()
        grid.setSpacing(10)
        for index, (tab_id, label, _module_path, _class_name) in enumerate(
            self.TAB_DEFS
        ):
            grid.addWidget(
                self._make_overview_card(tab_id, label), index // 3, index % 3
            )
        root.addLayout(grid)
        root.addStretch(1)
        return page

    def _build_status_summary(self, root: QVBoxLayout, parent: QWidget) -> None:
        items = self._overview_status_items()
        if not items:
            return
        grid = QGridLayout()
        grid.setSpacing(8)
        for index, (label, value, detail) in enumerate(items):
            card, layout = card_frame(
                parent=parent, margins=(10, 10, 10, 10), spacing=5
            )
            title = QLabel(label, card)
            title.setObjectName("MetricLabel")
            value_label = QLabel(value, card)
            value_label.setObjectName("ParamValue")
            layout.addWidget(title)
            layout.addWidget(value_label)
            if detail:
                layout.addWidget(muted_label(detail, word_wrap=True, parent=card))
            self._status_value_labels[label] = value_label
            grid.addWidget(card, index // 3, index % 3)
        root.addLayout(grid)

    def _overview_status_items(self) -> tuple[SummaryDefinition, ...]:
        base_items: tuple[SummaryDefinition, ...] = (
            (
                "\u529f\u80fd\u5165\u53e3",
                str(len(self.TAB_DEFS)),
                "\u5f53\u524d\u4e2d\u5fc3\u53ef\u8fbe\u7684\u5b50\u529f\u80fd\u6570",
            ),
            (
                "\u5df2\u52a0\u8f7d\u6a21\u5757",
                str(len(self._loaded_pages)),
                "\u6309\u9700\u52a0\u8f7d\uff0c\u51cf\u5c11\u542f\u52a8\u5f00\u9500",
            ),
            (
                "\u6700\u8fd1\u4f7f\u7528",
                str(len(self._recent_tab_ids)),
                f"\u6700\u591a\u4fdd\u7559 {self.RECENT_LIMIT} \u4e2a\u5165\u53e3",
            ),
        )
        return base_items + tuple(self.SUMMARY_ITEMS)

    def _refresh_status_summary(self) -> None:
        if not self._status_value_labels:
            return
        for label, value, _detail in self._overview_status_items():
            value_label = self._status_value_labels.get(label)
            if value_label is not None:
                value_label.setText(value)

    def _make_overview_card(self, tab_id: str, label: str) -> QWidget:
        card = overview_card_button(label, tab_id, parent=self)
        card.clicked.connect(
            lambda _checked=False, tid=tab_id: self.set_current_tab(tid)
        )
        return card

    def _on_tab_changed(self, index: int) -> None:
        page = self._load_tab(index)
        tab_id = self._tab_id_for_index(index)
        if page is not None and tab_id:
            self._record_recent_tab(tab_id)
        self._refresh_status_summary()

    def _load_tab(self, index: int) -> QWidget | None:
        tab_def_index = self._tab_def_index(index)
        if tab_def_index is None:
            return None

        tab_id, label, _module_path, _class_name = self.TAB_DEFS[tab_def_index]
        if tab_id in self._loaded_pages:
            return self._loaded_pages[tab_id]

        try:
            page = self._factories[tab_id]()
        except Exception as exc:
            logger.exception("Failed to lazy-load center tab %s", tab_id)
            page = error_state_widget(
                "\u529f\u80fd\u52a0\u8f7d\u5931\u8d25",
                f"{label} \u6682\u65f6\u65e0\u6cd5\u6253\u5f00\uff1a{exc}",
                action_text="\u91cd\u8bd5",
                action_callback=lambda tid=tab_id: self.set_current_tab(tid),
                parent=self,
            )
            self._replace_tab_widget(index, page, label)
            return page
        self._loaded_pages[tab_id] = page
        self._replace_tab_widget(index, page, label)
        self._refresh_status_summary()
        return page

    def _replace_tab_widget(self, index: int, page: QWidget, label: str) -> None:
        signal_blocker = QSignalBlocker(self._tabs)
        try:
            old_widget = self._tabs.widget(index)
            self._tabs.removeTab(index)
            if old_widget is not None:
                old_widget.deleteLater()
            self._tabs.insertTab(index, self._wrap_tab_page(page), label)
            self._tabs.setCurrentIndex(index)
        finally:
            del signal_blocker

    def _wrap_tab_page(self, page: QWidget) -> QScrollArea:
        """Keep dense child pages readable instead of shrinking controls below hints."""
        scroll = QScrollArea(self._tabs)
        scroll.setObjectName("CenterTabScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        page.setProperty("centerTabPage", True)
        minimum_readable_width = page.minimumSizeHint().width()
        if minimum_readable_width > 0:
            page.setMinimumWidth(minimum_readable_width)
        minimum_readable_height = max(
            page.minimumSizeHint().height(),
            page.sizeHint().height(),
        )
        if minimum_readable_height > 0:
            page.setMinimumHeight(minimum_readable_height)
        scroll.setWidget(page)
        return scroll

    def apply_navigation_context(self, context: dict | None) -> None:
        context = dict(context or {})
        requested = self._requested_tab(context)
        if not requested:
            return
        self.set_current_tab(requested, context=context)

    def set_current_tab(
        self, tab_id: str, context: dict | None = None
    ) -> QWidget | None:
        for index, (current_id, _label, _module, _cls) in enumerate(self.TAB_DEFS):
            if current_id == tab_id:
                tab_index = index + self._tab_index_offset()
                self._tabs.setCurrentIndex(tab_index)
                page = self._load_tab(tab_index)
                if page is not None:
                    self._record_recent_tab(tab_id)
                if page is not None and context:
                    self._forward_context_safely(tab_id, page, dict(context))
                self._refresh_status_summary()
                return page
        return None

    def _tab_index_offset(self) -> int:
        return 1 if self.SHOW_OVERVIEW else 0

    def _tab_def_index(self, tab_index: int) -> int | None:
        index = tab_index - self._tab_index_offset()
        if index < 0 or index >= len(self.TAB_DEFS):
            return None
        return index

    def _tab_id_for_index(self, tab_index: int) -> str:
        index = self._tab_def_index(tab_index)
        if index is None:
            return ""
        return self.TAB_DEFS[index][0]

    def _record_recent_tab(self, tab_id: str) -> None:
        if not tab_id:
            return
        self._recent_tab_ids = [item for item in self._recent_tab_ids if item != tab_id]
        self._recent_tab_ids.insert(0, tab_id)
        del self._recent_tab_ids[self.RECENT_LIMIT :]
        self._refresh_recent_label()
        self._refresh_status_summary()

    def _refresh_recent_label(self) -> None:
        if self._recent_lbl is None:
            return
        if not self._recent_tab_ids:
            self._recent_lbl.setText("\u6700\u8fd1\u4f7f\u7528\uff1a\u6682\u65e0")
            return
        labels = [self._label_for_tab(tab_id) for tab_id in self._recent_tab_ids]
        self._recent_lbl.setText("\u6700\u8fd1\u4f7f\u7528\uff1a" + " / ".join(labels))

    def _label_for_tab(self, tab_id: str) -> str:
        for current_id, label, _module, _cls in self.TAB_DEFS:
            if current_id == tab_id:
                return label
        return tab_id

    def _requested_tab(self, context: dict) -> str:
        for key in self.CONTEXT_KEYS:
            value = str(context.get(key, "") or "")
            if value:
                return value
        return ""

    def _forward_context(self, page: QWidget, context: dict) -> None:
        for handler_name in ("apply_navigation_context", "set_navigation_context"):
            handler = getattr(page, handler_name, None)
            if callable(handler):
                handler(dict(context))
                return

    def _forward_context_safely(
        self, tab_id: str, page: QWidget, context: dict
    ) -> None:
        try:
            self._forward_context(page, context)
        except Exception:
            logger.exception(
                "Failed to forward navigation context to center tab %s", tab_id
            )


__all__ = ["LazyTabCenterPage", "SummaryDefinition", "TabDefinition"]
