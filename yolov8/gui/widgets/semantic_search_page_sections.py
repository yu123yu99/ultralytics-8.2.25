#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Section builders extracted from SemanticSearchPage."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.ui_components import action_button

def _make_control_panel(self) -> QWidget:
    panel = QFrame()
    panel.setObjectName("AIControlPanel")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(14)

    # ── 搜索框区 ──────────────────────────────────────────────────
    search_group = self._section_title("文字语义搜索")
    layout.addWidget(search_group)

    self._search_input = QLineEdit()
    self._search_input.setObjectName("AITextInput")
    self._search_input.setPlaceholderText("例如：不戴安全帽的工人在二楼作业…")
    self._search_input.setMinimumHeight(36)
    self._search_input.returnPressed.connect(self._on_search)
    layout.addWidget(self._search_input)

    # Top-K 选择
    topk_row = QHBoxLayout()
    topk_row.addWidget(QLabel("返回数量"))
    self._topk_spin = QSpinBox()
    self._topk_spin.setRange(1, 50)
    self._topk_spin.setValue(self._DEFAULT_TOP_K)
    topk_row.addWidget(self._topk_spin)
    layout.addLayout(topk_row)

    self._search_btn = self._action_btn("语义搜索", "primary")
    self._search_btn.clicked.connect(self._on_search)
    layout.addWidget(self._search_btn)

    # ── 以图搜图 ──────────────────────────────────────────────────
    layout.addWidget(self._separator())
    layout.addWidget(self._section_title("以图搜图"))

    self._img_path_lbl = QLabel("尚未选择参考图片")
    self._img_path_lbl.setObjectName("AISecondaryText")
    self._img_path_lbl.setWordWrap(True)
    layout.addWidget(self._img_path_lbl)

    pick_btn = self._action_btn("选择参考图片", "secondary")
    pick_btn.clicked.connect(self._on_pick_image)
    layout.addWidget(pick_btn)

    self._img_search_btn = self._action_btn("执行以图搜图", "primary")
    self._img_search_btn.setEnabled(False)
    self._img_search_btn.clicked.connect(self._on_image_search)
    layout.addWidget(self._img_search_btn)
    self._selected_image_path: Optional[str] = None

    # ── 批量索引 ──────────────────────────────────────────────────
    layout.addWidget(self._separator())
    layout.addWidget(self._section_title("批量索引目录"))

    self._index_dir_lbl = QLabel("尚未选择目录")
    self._index_dir_lbl.setObjectName("AISecondaryText")
    self._index_dir_lbl.setWordWrap(True)
    layout.addWidget(self._index_dir_lbl)

    pick_dir_btn = self._action_btn("选择图片目录", "secondary")
    pick_dir_btn.clicked.connect(self._on_pick_dir)
    layout.addWidget(pick_dir_btn)

    self._index_btn = self._action_btn("开始批量索引", "success")
    self._index_btn.setEnabled(False)
    self._index_btn.clicked.connect(self._on_start_index)
    layout.addWidget(self._index_btn)

    self._index_progress = QProgressBar()
    self._index_progress.setObjectName("AIProgress")
    self._index_progress.setProperty("tone", "primary")
    self._index_progress.setRange(0, 0)
    self._index_progress.setVisible(False)
    self._index_progress.setFixedHeight(4)
    layout.addWidget(self._index_progress)

    layout.addStretch(1)
    return panel

def _make_result_area(self) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    # 结果区标题
    result_header = QHBoxLayout()
    self._result_count_lbl = QLabel("检索结果")
    self._result_count_lbl.setObjectName("AISectionTitle")
    result_header.addWidget(self._result_count_lbl)
    result_header.addStretch()

    clear_btn = action_button("清除结果", role="secondary")
    clear_btn.clicked.connect(self._clear_results)
    result_header.addWidget(clear_btn)
    layout.addLayout(result_header)

    # 滚动流式结果区
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setObjectName("AIResultScroll")

    self._result_container = QWidget()
    self._result_container.setObjectName("AIResultSurface")
    self._flow_layout = QGridLayout(self._result_container)
    self._flow_layout.setContentsMargins(12, 12, 12, 12)
    self._flow_layout.setSpacing(10)
    self._flow_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    # 空状态提示
    self._empty_state = self._make_empty_state()
    self._flow_layout.addWidget(self._empty_state, 0, 0, 1, 1)

    scroll.setWidget(self._result_container)
    layout.addWidget(scroll, 1)

    # 搜索进度条
    self._search_progress = QProgressBar()
    self._search_progress.setObjectName("AIProgress")
    self._search_progress.setProperty("tone", "primary")
    self._search_progress.setRange(0, 0)
    self._search_progress.setVisible(False)
    self._search_progress.setFixedHeight(3)
    layout.addWidget(self._search_progress)

    return container

def _make_empty_state(self) -> QWidget:
    w = QWidget()
    w.setFixedHeight(200)
    layout = QVBoxLayout(w)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.setSpacing(8)
    icon = QLabel("◎")
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setObjectName("AIEmptyIcon")
    layout.addWidget(icon)
    hint = QLabel("在左侧输入关键词，点击搜索开始检索历史帧")
    hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    hint.setObjectName("AIDimText")
    layout.addWidget(hint)
    return w

def _make_status_bar(self) -> QLabel:
    lbl = QLabel("就绪 — CLIP + FAISS 语义引擎")
    lbl.setObjectName("AIStatusLabel")
    return lbl

# ------------------------------------------------------------------
# 样式助手
# ------------------------------------------------------------------

def _section_title(self, text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("AISectionTitle")
    return lbl

def _separator(self) -> QFrame:
    sep = QFrame()
    sep.setObjectName("AISeparator")
    sep.setFixedHeight(1)
    return sep

def _action_btn(self, text: str, role: str) -> QPushButton:
    return action_button(text, role=role)

def install_semantic_search_page_sections(page_cls) -> None:
    page_cls._make_control_panel = _make_control_panel
    page_cls._make_result_area = _make_result_area
    page_cls._make_empty_state = _make_empty_state
    page_cls._make_status_bar = _make_status_bar
    page_cls._section_title = _section_title
    page_cls._separator = _separator
    page_cls._action_btn = _action_btn


__all__ = [
    "_action_btn",
    "_make_control_panel",
    "_make_empty_state",
    "_make_result_area",
    "_make_status_bar",
    "_section_title",
    "_separator",
    "install_semantic_search_page_sections",
]
