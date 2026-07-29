#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增强版快捷键设置对话框。"""

from __future__ import annotations

from typing import Any, ClassVar

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ShortcutSettingsDialogEnhanced(QDialog):
    """提供快捷键浏览、筛选、导入导出和重置能力。"""

    shortcuts_changed = Signal()

    CATEGORY_NAMES: ClassVar[dict[str, str]] = {
        "file": "文件操作",
        "detection": "检测控制",
        "view": "视图控制",
        "training": "训练控制",
        "tools": "工具功能",
        "system": "系统操作",
    }

    def __init__(self, customizer: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.customizer = customizer
        self._category_trees: dict[str, QTreeWidget] = {}
        self._all_items: list[tuple[str, QTreeWidgetItem]] = []

        self.setWindowTitle("快捷键设置")
        self.setMinimumSize(800, 600)
        self.resize(920, 680)

        self._build_ui()
        self.load_shortcuts()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("快捷键设置")
        title.setStyleSheet("font-size: 18px; font-weight: 600;")
        root.addWidget(title)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("搜索动作名称、分类或快捷键")
        self.search_input.textChanged.connect(self._apply_filter)
        root.addWidget(self.search_input)

        self.tab_widget = QTabWidget(self)
        root.addWidget(self.tab_widget, 1)

        actions_layout = QHBoxLayout()
        actions_layout.addStretch()

        self.reset_btn = QPushButton("重置默认", self)
        self.reset_btn.clicked.connect(self._reset_shortcuts)
        actions_layout.addWidget(self.reset_btn)

        self.import_btn = QPushButton("导入", self)
        self.import_btn.clicked.connect(self._import_shortcuts)
        actions_layout.addWidget(self.import_btn)

        self.export_btn = QPushButton("导出", self)
        self.export_btn.clicked.connect(self._export_shortcuts)
        actions_layout.addWidget(self.export_btn)

        self.apply_btn = QPushButton("应用", self)
        self.apply_btn.clicked.connect(self._apply_shortcuts)
        actions_layout.addWidget(self.apply_btn)

        self.close_btn = QPushButton("关闭", self)
        self.close_btn.clicked.connect(self.close)
        actions_layout.addWidget(self.close_btn)

        root.addLayout(actions_layout)

    def get_category_name(self, category: str) -> str:
        """返回分类的中文名称。"""
        return self.CATEGORY_NAMES.get(category, category)

    def load_shortcuts(self) -> None:
        """从 customizer 读取快捷键并刷新界面。"""
        self.tab_widget.clear()
        self._category_trees.clear()
        self._all_items.clear()

        category_map = {}
        getter = getattr(self.customizer, "get_shortcuts_by_category", None)
        if callable(getter):
            category_map = getter() or {}

        for category, shortcuts in category_map.items():
            tree = self._create_tree()
            for action_id, shortcut in (shortcuts or {}).items():
                item = QTreeWidgetItem(
                    [
                        self._get_action_name(action_id),
                        str(shortcut or ""),
                    ]
                )
                item.setData(0, Qt.ItemDataRole.UserRole, action_id)
                item.setData(1, Qt.ItemDataRole.UserRole, category)
                tree.addTopLevelItem(item)
                self._all_items.append((category, item))

            self._category_trees[category] = tree
            self.tab_widget.addTab(tree, self.get_category_name(category))

        if self.tab_widget.count() == 0:
            empty_tree = self._create_tree()
            self.tab_widget.addTab(empty_tree, "暂无快捷键")

    def _create_tree(self) -> QTreeWidget:
        tree = QTreeWidget(self)
        tree.setColumnCount(2)
        tree.setHeaderLabels(["动作", "快捷键"])
        tree.setAlternatingRowColors(True)
        tree.setRootIsDecorated(False)
        tree.setUniformRowHeights(True)
        return tree

    def _get_action_name(self, action_id: str) -> str:
        getter = getattr(self.customizer, "get_action_name", None)
        if callable(getter):
            try:
                return getter(action_id)
            except Exception:
                return action_id
        return action_id

    def _apply_filter(self, keyword: str) -> None:
        normalized = keyword.strip().lower()
        for category, item in self._all_items:
            action_id = item.data(0, Qt.ItemDataRole.UserRole) or ""
            category_name = self.get_category_name(category)
            haystack = " ".join(
                [
                    str(item.text(0)),
                    str(item.text(1)),
                    str(action_id),
                    category,
                    category_name,
                ]
            ).lower()
            item.setHidden(bool(normalized) and normalized not in haystack)

    def _reset_shortcuts(self) -> None:
        answer = QMessageBox.question(
            self,
            "重置快捷键",
            "确定要恢复默认快捷键设置吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        resetter = getattr(self.customizer, "reset_to_default", None)
        if callable(resetter):
            resetter()
        self.load_shortcuts()

    def _import_shortcuts(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入快捷键",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if not file_path:
            return

        importer = getattr(self.customizer, "import_shortcuts", None)
        if callable(importer):
            importer(file_path)
        self.load_shortcuts()

    def _export_shortcuts(self) -> None:
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出快捷键",
            "shortcuts.json",
            "JSON Files (*.json);;All Files (*)",
        )
        if not file_path:
            return

        exporter = getattr(self.customizer, "export_shortcuts", None)
        if callable(exporter):
            exporter(file_path)

    def _apply_shortcuts(self) -> None:
        self.shortcuts_changed.emit()
        QMessageBox.information(self, "快捷键设置", "快捷键设置已应用。")
