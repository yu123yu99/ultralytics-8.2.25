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

_BG_PRIMARY   = "#0A0E1A"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"

def _make_control_panel(self) -> QWidget:
    panel = QFrame()
    panel.setObjectName("CtrlPanel")
    panel.setStyleSheet(f"""
        QFrame#CtrlPanel {{
            background: {_BG_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 10px;
        }}
    """)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(14)

    # ── 搜索框区 ──────────────────────────────────────────────────
    search_group = self._section_title("文字语义搜索")
    layout.addWidget(search_group)

    self._search_input = QLineEdit()
    self._search_input.setObjectName("SearchInput")
    self._search_input.setPlaceholderText("例如：不戴安全帽的工人在二楼作业…")
    self._search_input.setMinimumHeight(36)
    self._search_input.setStyleSheet(f"""
        QLineEdit#SearchInput {{
            background: {_BG_PRIMARY};
            border: 1px solid {_BORDER};
            border-radius: 8px;
            color: {_TEXT_PRIMARY};
            font-size: 12px;
            padding: 0 10px;
        }}
        QLineEdit#SearchInput:focus {{
            border: 1px solid {_CYAN};
        }}
    """)
    self._search_input.returnPressed.connect(self._on_search)
    layout.addWidget(self._search_input)

    # Top-K 选择
    topk_row = QHBoxLayout()
    topk_row.addWidget(QLabel("返回数量"))
    self._topk_spin = QSpinBox()
    self._topk_spin.setRange(1, 50)
    self._topk_spin.setValue(self._DEFAULT_TOP_K)
    self._topk_spin.setStyleSheet(self._spin_style())
    topk_row.addWidget(self._topk_spin)
    layout.addLayout(topk_row)

    self._search_btn = self._action_btn("语义搜索", _CYAN)
    self._search_btn.clicked.connect(self._on_search)
    layout.addWidget(self._search_btn)

    # ── 以图搜图 ──────────────────────────────────────────────────
    layout.addWidget(self._separator())
    layout.addWidget(self._section_title("以图搜图"))

    self._img_path_lbl = QLabel("尚未选择参考图片")
    self._img_path_lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 10px; padding: 4px;"
    )
    self._img_path_lbl.setWordWrap(True)
    layout.addWidget(self._img_path_lbl)

    pick_btn = self._action_btn("选择参考图片", "#6366F1")
    pick_btn.clicked.connect(self._on_pick_image)
    layout.addWidget(pick_btn)

    self._img_search_btn = self._action_btn("执行以图搜图", "#6366F1")
    self._img_search_btn.setEnabled(False)
    self._img_search_btn.clicked.connect(self._on_image_search)
    layout.addWidget(self._img_search_btn)
    self._selected_image_path: Optional[str] = None

    # ── 批量索引 ──────────────────────────────────────────────────
    layout.addWidget(self._separator())
    layout.addWidget(self._section_title("批量索引目录"))

    self._index_dir_lbl = QLabel("尚未选择目录")
    self._index_dir_lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 10px; padding: 4px;"
    )
    self._index_dir_lbl.setWordWrap(True)
    layout.addWidget(self._index_dir_lbl)

    pick_dir_btn = self._action_btn("选择图片目录", "#10B981")
    pick_dir_btn.clicked.connect(self._on_pick_dir)
    layout.addWidget(pick_dir_btn)

    self._index_btn = self._action_btn("开始批量索引", "#10B981")
    self._index_btn.setEnabled(False)
    self._index_btn.clicked.connect(self._on_start_index)
    layout.addWidget(self._index_btn)

    self._index_progress = QProgressBar()
    self._index_progress.setRange(0, 0)
    self._index_progress.setVisible(False)
    self._index_progress.setFixedHeight(4)
    self._index_progress.setStyleSheet(f"""
        QProgressBar {{
            background: {_BG_PRIMARY};
            border: none;
            border-radius: 2px;
        }}
        QProgressBar::chunk {{
            background: {_CYAN};
            border-radius: 2px;
        }}
    """)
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
    self._result_count_lbl.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
    )
    result_header.addWidget(self._result_count_lbl)
    result_header.addStretch()

    clear_btn = QPushButton("清除结果")
    clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    clear_btn.setStyleSheet(f"""
        QPushButton {{
            background: transparent;
            border: 1px solid {_BORDER};
            border-radius: 6px;
            color: {_TEXT_MUTED};
            font-size: 11px;
            padding: 4px 10px;
        }}
        QPushButton:hover {{
            border-color: {_CYAN};
            color: {_CYAN};
        }}
    """)
    clear_btn.clicked.connect(self._clear_results)
    result_header.addWidget(clear_btn)
    layout.addLayout(result_header)

    # 滚动流式结果区
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setObjectName("ResultScroll")
    scroll.setStyleSheet(f"""
        QScrollArea#ResultScroll {{
            background: {_BG_PRIMARY};
            border: 1px solid {_BORDER};
            border-radius: 10px;
        }}
        QScrollBar:vertical {{
            width: 4px;
            background: transparent;
        }}
        QScrollBar::handle:vertical {{
            background: {_BORDER};
            border-radius: 2px;
        }}
    """)

    self._result_container = QWidget()
    self._result_container.setStyleSheet(f"background: {_BG_PRIMARY};")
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
    self._search_progress.setRange(0, 0)
    self._search_progress.setVisible(False)
    self._search_progress.setFixedHeight(3)
    self._search_progress.setStyleSheet(f"""
        QProgressBar {{
            background: {_BORDER};
            border: none;
            border-radius: 1px;
        }}
        QProgressBar::chunk {{
            background: {_CYAN};
            border-radius: 1px;
        }}
    """)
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
    icon.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 32px;")
    layout.addWidget(icon)
    hint = QLabel("在左侧输入关键词，点击搜索开始检索历史帧")
    hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    hint.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 12px;")
    layout.addWidget(hint)
    return w

def _make_status_bar(self) -> QLabel:
    lbl = QLabel("就绪 — CLIP + FAISS 语义引擎")
    lbl.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 10px; padding: 4px 8px;"
    )
    return lbl

# ------------------------------------------------------------------
# 样式助手
# ------------------------------------------------------------------

def _section_title(self, text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 10px; "
        f"font-weight: bold; letter-spacing: 0.8px; "
        f"padding-bottom: 2px;"
    )
    return lbl

def _separator(self) -> QFrame:
    sep = QFrame()
    sep.setFixedHeight(1)
    sep.setStyleSheet(f"background: {_BORDER};")
    return sep

def _action_btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setMinimumHeight(34)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(f"""
        QPushButton {{
            background: {color}22;
            border: 1px solid {color}55;
            border-radius: 7px;
            color: {color};
            font-size: 12px;
            font-weight: 600;
        }}
        QPushButton:hover {{
            background: {color}33;
            border: 1px solid {color};
        }}
        QPushButton:disabled {{
            background: #1A2035;
            border: 1px solid #1A2035;
            color: #374151;
        }}
    """)
    return btn

def _spin_style(self) -> str:
    return f"""
        QSpinBox {{
            background: {_BG_PRIMARY};
            border: 1px solid {_BORDER};
            border-radius: 6px;
            color: {_TEXT_PRIMARY};
            font-size: 12px;
            padding: 2px 6px;
        }}
    """

def install_semantic_search_page_sections(page_cls) -> None:
    page_cls._make_control_panel = _make_control_panel
    page_cls._make_result_area = _make_result_area
    page_cls._make_empty_state = _make_empty_state
    page_cls._make_status_bar = _make_status_bar
    page_cls._section_title = _section_title
    page_cls._separator = _separator
    page_cls._action_btn = _action_btn
    page_cls._spin_style = _spin_style


__all__ = [
    "_action_btn",
    "_make_control_panel",
    "_make_empty_state",
    "_make_result_area",
    "_make_status_bar",
    "_section_title",
    "_separator",
    "_spin_style",
    "install_semantic_search_page_sections",
]
