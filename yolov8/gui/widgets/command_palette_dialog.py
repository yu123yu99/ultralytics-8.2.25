#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command palette for fast GUI navigation."""
from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout

from yolov8.gui.widgets.ui_components import (
    create_action_toolbar,
    empty_state_widget,
    muted_label,
    section_title,
)


NavigationTarget = dict[str, str]

_PINYIN_ALIASES: tuple[tuple[str, str], ...] = (
    ("\u6a21\u578b\u8bc4\u4f30", "moxingpinggu mxpg"),
    ("\u6a21\u578b\u4ea4\u4ed8", "moxingjiaofu mxjf"),
    ("\u6a21\u578b", "moxing mx"),
    ("\u8bc4\u4f30", "pinggu pg"),
    ("\u9a8c\u8bc1", "yanzheng yz"),
    ("\u5bf9\u6bd4", "duibi db"),
    ("\u6027\u80fd", "xingneng xn"),
    ("\u63d2\u4ef6", "chajian cj"),
    ("\u5e02\u573a", "shichang sc"),
    ("\u6570\u636e\u96c6", "shujuji sjj"),
    ("\u6570\u636e", "shuju sj"),
    ("\u8fd0\u7ef4", "yunwei yw"),
    ("\u6cbb\u7406", "zhili zl"),
    ("\u591a\u7ad9\u70b9", "duozhandian dzd"),
    ("\u7ad9\u70b9", "zhandian zd"),
    ("\u7cfb\u7edf", "xitong xt"),
    ("\u5b89\u5168", "anquan aq"),
    ("\u5ba1\u8ba1", "shenji sj"),
    ("\u6444\u50cf\u5934", "shexiangtou sxt"),
    ("\u611f\u77e5", "ganzhi gz"),
    ("\u63a5\u5165", "jieru jr"),
    ("\u90e8\u7f72", "bushu bs"),
    ("\u5bfc\u51fa", "daochu dc"),
    ("\u91cf\u5316", "lianghua lh"),
    ("\u526a\u679d", "jianzhi jz"),
    ("\u538b\u7f29", "yasuo ys"),
    ("\u641c\u7d22", "sousuo ss"),
    ("\u8bad\u7ec3", "xunlian xl"),
)


class CommandPaletteDialog(QDialog):
    """Searchable launcher for visible pages and hidden center tabs."""

    target_selected = Signal(str)
    _favorite_page_ids: ClassVar[set[str]] = set()
    _recent_page_ids: ClassVar[list[str]] = []
    _recent_limit = 8
    _favorite_config_key = "gui.command_palette.favorites"
    _recent_config_key = "gui.command_palette.recent"
    _suggestion_page_ids = ("rtsp_manager", "validate", "market", "dataset", "model_delivery")

    def __init__(self, targets: Iterable[NavigationTarget], parent=None, config_manager=None) -> None:
        super().__init__(parent)
        self._config_manager = config_manager
        self._targets = list(targets)
        self._target_by_id = {target.get("page_id", ""): target for target in self._targets}
        self._load_persisted_state()
        self._search_edit = QLineEdit(self)
        self._result_list = QListWidget(self)
        self._status_label = muted_label("", parent=self)
        self._favorite_btn = None
        self._empty_state = empty_state_widget(
            "\u6ca1\u6709\u627e\u5230\u7cbe\u786e\u5339\u914d",
            "\u4e0b\u65b9\u5df2\u7ed9\u51fa\u51e0\u4e2a\u5e38\u7528\u5165\u53e3\uff1b\u4f60\u4e5f\u53ef\u4ee5\u5c1d\u8bd5 RTSP\u3001\u6a21\u578b\u9a8c\u8bc1\u3001\u63d2\u4ef6\u5e02\u573a\u3002",
            parent=self,
        )
        self._build_ui()
        self._refresh_results()

    @classmethod
    def _reset_state_for_tests(cls) -> None:
        cls._favorite_page_ids.clear()
        cls._recent_page_ids.clear()

    def _load_persisted_state(self) -> None:
        if self._config_manager is None:
            return
        try:
            favorites = self._config_manager.get(self._favorite_config_key, [])
            recent = self._config_manager.get(self._recent_config_key, [])
        except Exception:
            return
        if isinstance(favorites, list):
            type(self)._favorite_page_ids = {
                str(page_id) for page_id in favorites if str(page_id) in self._target_by_id
            }
        if isinstance(recent, list):
            type(self)._recent_page_ids = [
                str(page_id) for page_id in recent if str(page_id) in self._target_by_id
            ][: self._recent_limit]

    def _save_persisted_state(self) -> None:
        if self._config_manager is None:
            return
        try:
            self._config_manager.set(self._favorite_config_key, sorted(type(self)._favorite_page_ids))
            self._config_manager.set(self._recent_config_key, list(type(self)._recent_page_ids))
            self._config_manager.save()
        except Exception:
            return

    def _build_ui(self) -> None:
        self.setWindowTitle("\u5168\u5c40\u641c\u7d22")
        self.setModal(False)
        self.resize(680, 500)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(10)

        root.addWidget(section_title("\u5168\u5c40\u641c\u7d22\u4e0e\u5feb\u901f\u8df3\u8f6c", parent=self))
        root.addWidget(
            muted_label(
                "\u652f\u6301\u4e2d\u6587\u3001\u62fc\u97f3\u3001page_id \u548c\u6a21\u7cca\u5339\u914d\uff1b"
                "Enter \u8df3\u8f6c\uff0cCtrl+D \u6536\u85cf\u5f53\u524d\u529f\u80fd\u3002",
                word_wrap=True,
                parent=self,
            )
        )

        self._search_edit.setPlaceholderText("\u4f8b\u5982\uff1a\u9a8c\u8bc1 / yanzheng / RTSP / validate")
        self._search_edit.setAccessibleName("\u5168\u5c40\u641c\u7d22\u8f93\u5165\u6846")
        self._search_edit.textChanged.connect(self._refresh_results)
        self._search_edit.returnPressed.connect(self._activate_current)
        root.addWidget(self._search_edit)

        self._result_list.setObjectName("CommandPaletteResults")
        self._result_list.setAccessibleName("\u5168\u5c40\u641c\u7d22\u7ed3\u679c")
        self._result_list.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._result_list.itemActivated.connect(self._activate_item)
        self._result_list.currentItemChanged.connect(lambda _current, _previous: self._refresh_action_state())
        root.addWidget(self._result_list, 1)
        self._empty_state.hide()
        root.addWidget(self._empty_state)

        action_row = QHBoxLayout()
        action_row.addWidget(self._status_label, 1)
        action_toolbar = create_action_toolbar(
            (
                ("\u6536\u85cf\u5f53\u524d", self._toggle_current_favorite, "secondary"),
                ("\u6e05\u7a7a\u6700\u8fd1", self._clear_recent, "secondary"),
            ),
            parent=self,
        )
        toolbar_buttons = action_toolbar.findChildren(QPushButton)
        if toolbar_buttons:
            self._favorite_btn = toolbar_buttons[0]
        action_row.addWidget(action_toolbar)
        root.addLayout(action_row)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._search_edit.setFocus(Qt.FocusReason.PopupFocusReason)
        self._search_edit.selectAll()

    def _refresh_results(self) -> None:
        query = self._search_edit.text().strip().lower()
        self._result_list.clear()
        targets = self._ordered_default_targets() if not query else self._filtered_targets(query)
        no_direct_results = bool(query) and not targets
        if no_direct_results:
            targets = self._suggestion_targets()
        for target in targets:
            item = QListWidgetItem(self._format_target(target, query))
            item.setData(Qt.ItemDataRole.UserRole, target["page_id"])
            self._result_list.addItem(item)
        if self._result_list.count() > 0:
            self._result_list.setCurrentRow(0)
        self._empty_state.setVisible(no_direct_results)
        if no_direct_results:
            self._status_label.setText("\u672a\u627e\u5230\u7cbe\u786e\u5339\u914d\uff0c\u5df2\u663e\u793a\u63a8\u8350\u5165\u53e3")
        elif query:
            self._status_label.setText(f"\u5df2\u5339\u914d {self._result_list.count()} \u9879")
        else:
            self._status_label.setText("\u4f18\u5148\u663e\u793a\u6536\u85cf\u548c\u6700\u8fd1\u4f7f\u7528")
        self._refresh_action_state()

    def _ordered_default_targets(self) -> list[NavigationTarget]:
        ordered_ids: list[str] = []
        for page_id in self._original_ordered_ids():
            if page_id in type(self)._favorite_page_ids:
                ordered_ids.append(page_id)
        for page_id in type(self)._recent_page_ids:
            if page_id not in ordered_ids:
                ordered_ids.append(page_id)
        for page_id in self._original_ordered_ids():
            if page_id not in ordered_ids:
                ordered_ids.append(page_id)
        return [self._target_by_id[page_id] for page_id in ordered_ids if page_id in self._target_by_id][:80]

    def _original_ordered_ids(self) -> list[str]:
        return [target.get("page_id", "") for target in self._targets]

    def _filtered_targets(self, query: str) -> list[NavigationTarget]:
        ranked: list[tuple[int, int, NavigationTarget]] = []
        for index, target in enumerate(self._targets):
            score = self._match_score(query, target)
            if score is None:
                continue
            page_id = target.get("page_id", "")
            if page_id in type(self)._favorite_page_ids:
                score += 80
            if page_id in type(self)._recent_page_ids:
                score += 40
            ranked.append((score, -index, target))
        ranked.sort(reverse=True)
        return [target for _score, _index, target in ranked[:80]]

    def _suggestion_targets(self) -> list[NavigationTarget]:
        suggestions: list[NavigationTarget] = []
        for page_id in self._suggestion_page_ids:
            target = self._target_by_id.get(page_id)
            if target is not None:
                suggestions.append(target)
        return suggestions

    def _match_score(self, query: str, target: NavigationTarget) -> int | None:
        haystack = self._search_text(target)
        compact_query = query.replace(" ", "")
        compact_haystack = haystack.replace(" ", "")
        if query in haystack:
            return 1000 - haystack.find(query)
        if all(token in haystack for token in query.split()):
            return 900
        if self._is_subsequence(compact_query, compact_haystack):
            return 500 - min(len(compact_haystack), 300)
        return None

    def _search_text(self, target: NavigationTarget) -> str:
        text = " ".join(
            (
                target.get("label", ""),
                target.get("page_id", ""),
                target.get("group", ""),
                target.get("keywords", ""),
            )
        )
        aliases = [alias for phrase, alias in _PINYIN_ALIASES if phrase in text]
        return f"{text} {' '.join(aliases)}".lower()

    @staticmethod
    def _is_subsequence(query: str, text: str) -> bool:
        if not query:
            return True
        iterator = iter(text)
        return all(char in iterator for char in query)

    def _format_target(self, target: NavigationTarget, query: str = "") -> str:
        page_id = target.get("page_id", "")
        label = self._highlight(target.get("label", page_id), query)
        group = target.get("group", "")
        favorite = "[*]" if page_id in type(self)._favorite_page_ids else "[ ]"
        recent = " \u00b7 \u6700\u8fd1" if page_id in type(self)._recent_page_ids else ""
        return f"{favorite} {label}{recent}\n{group} -> {page_id}"

    @staticmethod
    def _highlight(text: str, query: str) -> str:
        if not query:
            return text
        index = text.lower().find(query.lower())
        if index < 0:
            return text
        end = index + len(query)
        return f"{text[:index]}\u3010{text[index:end]}\u3011{text[end:]}"

    def _activate_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        page_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not page_id:
            return
        self._remember_recent(page_id)
        self.target_selected.emit(page_id)
        self.accept()

    def _activate_current(self) -> None:
        self._activate_item(self._result_list.currentItem())

    def _remember_recent(self, page_id: str) -> None:
        recent = [item for item in type(self)._recent_page_ids if item != page_id]
        recent.insert(0, page_id)
        del recent[self._recent_limit:]
        type(self)._recent_page_ids = recent
        self._save_persisted_state()

    def _toggle_current_favorite(self) -> None:
        item = self._result_list.currentItem()
        if item is None:
            return
        page_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not page_id:
            return
        if page_id in type(self)._favorite_page_ids:
            type(self)._favorite_page_ids.remove(page_id)
        else:
            type(self)._favorite_page_ids.add(page_id)
        self._save_persisted_state()
        self._refresh_results()

    def _clear_recent(self) -> None:
        type(self)._recent_page_ids.clear()
        self._save_persisted_state()
        self._refresh_results()

    def _refresh_action_state(self) -> None:
        item = self._result_list.currentItem()
        page_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item is not None else ""
        if self._favorite_btn is None:
            return
        if not page_id:
            self._favorite_btn.setEnabled(False)
            self._favorite_btn.setText("\u6536\u85cf\u5f53\u524d")
            return
        self._favorite_btn.setEnabled(True)
        if page_id in type(self)._favorite_page_ids:
            self._favorite_btn.setText("\u53d6\u6d88\u6536\u85cf")
        else:
            self._favorite_btn.setText("\u6536\u85cf\u5f53\u524d")

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._activate_current()
            return
        if event.key() == Qt.Key.Key_D and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._toggle_current_favorite()
            return
        super().keyPressEvent(event)


__all__ = ["CommandPaletteDialog", "NavigationTarget"]
