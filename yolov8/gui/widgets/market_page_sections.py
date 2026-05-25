#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from MarketPage."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_CYAN_DIM = "rgba(0,229,255,0.08)"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"


def _setup_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")
    splitter.addWidget(self._make_plugin_list())
    splitter.addWidget(self._make_detail_panel())
    splitter.setSizes([500, 660])
    root.addWidget(splitter, 1)


def _make_header(self) -> QWidget:
    widget = QWidget()
    widget.setStyleSheet(
        f"""
            QWidget {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon = QLabel("🛒")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setStyleSheet(
        """
            background: rgba(99,102,241,0.2); border-radius: 8px;
            font-size: 18px;
        """
    )
    layout.addWidget(icon)

    col = QVBoxLayout()
    col.setSpacing(2)
    title = QLabel("算法插件市场")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
    col.addWidget(title)
    sub = QLabel("热插拔式功能扩展 — 一键启动语音播报、手势控制、RTSP流调度等工业级插件")
    sub.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    import_btn = self._action_btn("+ 导入自定义插件", _CYAN)
    import_btn.clicked.connect(self._on_import_plugin)
    layout.addWidget(import_btn)
    return widget


def _make_plugin_list(self) -> QWidget:
    widget = QFrame()
    widget.setObjectName("PluginListPanel")
    widget.setStyleSheet(
        f"""
            QFrame#PluginListPanel {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)

    title_row = QHBoxLayout()
    title = QLabel("已安装插件")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;")
    title_row.addWidget(title)
    title_row.addStretch()
    self._inst_count = QLabel("0 个")
    self._inst_count.setStyleSheet(f"color: {_CYAN}; font-size: 11px; font-weight: 600;")
    title_row.addWidget(self._inst_count)
    layout.addLayout(title_row)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet(
        f"""
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollBar:vertical {{
                width: 4px;
                background: transparent;
            }}
            QScrollBar::handle:vertical {{
                background: {_BORDER};
                border-radius: 2px;
            }}
        """
    )
    self._card_container = QWidget()
    self._card_container.setStyleSheet("background: transparent;")
    self._card_layout = QVBoxLayout(self._card_container)
    self._card_layout.setContentsMargins(0, 0, 0, 0)
    self._card_layout.setSpacing(8)
    self._card_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    scroll.setWidget(self._card_container)
    layout.addWidget(scroll, 1)
    return widget


def _make_detail_panel(self) -> QWidget:
    widget = QFrame()
    widget.setObjectName("DetailPanel")
    widget.setStyleSheet(
        f"""
            QFrame#DetailPanel {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(12)

    self._empty_detail = QLabel("← 从左侧选择插件查看详情")
    self._empty_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._empty_detail.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 13px;")
    layout.addWidget(self._empty_detail)

    self._detail_content = QWidget()
    self._detail_content.setVisible(False)
    detail_layout = QVBoxLayout(self._detail_content)
    detail_layout.setContentsMargins(0, 0, 0, 0)
    detail_layout.setSpacing(12)

    title_row = QHBoxLayout()
    self._d_icon = QLabel()
    self._d_icon.setFixedSize(48, 48)
    self._d_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._d_icon.setStyleSheet(
        f"background: {_CYAN_DIM}; border-radius: 10px; font-size: 24px;"
    )
    title_row.addWidget(self._d_icon)
    tc = QVBoxLayout()
    tc.setSpacing(2)
    self._d_name = QLabel()
    self._d_name.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 16px; font-weight: 700;"
    )
    tc.addWidget(self._d_name)
    self._d_meta = QLabel()
    self._d_meta.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    tc.addWidget(self._d_meta)
    title_row.addLayout(tc, 1)
    detail_layout.addLayout(title_row)

    self._d_sep = QFrame()
    self._d_sep.setFixedHeight(1)
    self._d_sep.setStyleSheet(f"background: {_BORDER};")
    detail_layout.addWidget(self._d_sep)

    self._d_desc = QTextEdit()
    self._d_desc.setReadOnly(True)
    self._d_desc.setMaximumHeight(100)
    self._d_desc.setStyleSheet(
        f"""
            QTextEdit {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 8px;
                color: {_TEXT_PRIMARY};
                font-size: 12px;
                padding: 6px;
            }}
        """
    )
    detail_layout.addWidget(self._d_desc)

    dep_lbl = QLabel("依赖库")
    dep_lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 10px; font-weight: bold; letter-spacing: 0.8px;"
    )
    detail_layout.addWidget(dep_lbl)
    self._d_deps = QLabel()
    self._d_deps.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 12px;")
    self._d_deps.setWordWrap(True)
    detail_layout.addWidget(self._d_deps)

    self._dep_check_lbl = QLabel("")
    self._dep_check_lbl.setWordWrap(True)
    self._dep_check_lbl.setStyleSheet(f"color: {_WARN}; font-size: 11px;")
    detail_layout.addWidget(self._dep_check_lbl)

    log_lbl = QLabel("运行日志")
    log_lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 10px; font-weight: bold; letter-spacing: 0.8px;"
    )
    detail_layout.addWidget(log_lbl)
    self._d_log = QTextEdit()
    self._d_log.setReadOnly(True)
    self._d_log.setStyleSheet(
        f"""
            QTextEdit {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 8px;
                color: {_TEXT_PRIMARY};
                font-size: 11px;
            font-family: 'Cascadia Code', 'Consolas', 'Courier New';
            }}
        """
    )
    detail_layout.addWidget(self._d_log, 1)

    btn_row = QHBoxLayout()
    self._start_btn = self._action_btn("▶ 启动插件", _SUCCESS)
    self._start_btn.clicked.connect(self._on_start_plugin)
    self._stop_btn = self._action_btn("■ 停止插件", _ERROR)
    self._stop_btn.clicked.connect(self._on_stop_plugin)
    self._check_dep_btn = self._action_btn("🔍 检查依赖", _WARN)
    self._check_dep_btn.clicked.connect(self._on_check_deps)
    btn_row.addWidget(self._start_btn)
    btn_row.addWidget(self._stop_btn)
    btn_row.addWidget(self._check_dep_btn)
    btn_row.addStretch()
    detail_layout.addLayout(btn_row)

    layout.addWidget(self._detail_content, 1)
    return widget


def _action_btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setMinimumHeight(32)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"""
            QPushButton {{
                background: {color}22;
                border: 1px solid {color}55;
                border-radius: 7px;
                color: {color};
                font-size: 12px; font-weight: 600;
                padding: 4px 12px;
            }}
            QPushButton:hover {{
                background: {color}33;
                border: 1px solid {color};
            }}
        """
    )
    return btn


def install_market_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._make_plugin_list = _make_plugin_list
    page_cls._make_detail_panel = _make_detail_panel
    page_cls._action_btn = _action_btn


__all__ = [
    "_action_btn",
    "_make_detail_panel",
    "_make_header",
    "_make_plugin_list",
    "_setup_ui",
    "install_market_page_sections",
]
