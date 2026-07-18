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
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from yolov8.gui.widgets.market_gesture_settings import GestureSettingsWidget
from yolov8.gui.widgets.market_tts_settings import TTSSettingsWidget
from yolov8.gui.widgets.market_voice_settings import VoiceAssistantSettingsWidget


def _setup_ui(self) -> None:
    theme = self._theme
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {theme.border}; }}")
    splitter.addWidget(self._make_plugin_list())
    splitter.addWidget(self._make_detail_panel())
    splitter.setSizes([500, 660])
    root.addWidget(splitter, 1)


def _make_header(self) -> QWidget:
    theme = self._theme
    widget = QWidget()
    widget.setObjectName("PluginMarketHeader")
    widget.setStyleSheet(
        f"""
            QWidget#PluginMarketHeader {{
                background: {theme.surface};
                border: 1px solid {theme.border};
                border-radius: 8px;
            }}
        """
    )
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon = QLabel()
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setPixmap(
        self.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon).pixmap(18, 18)
    )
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
    title.setStyleSheet(f"color: {theme.primary_text}; font-size: 15px; font-weight: 700;")
    col.addWidget(title)
    sub = QLabel("统一配置交互插件，并快速进入报警与视频流专用管理页")
    sub.setStyleSheet(f"color: {theme.muted_text}; font-size: 11px;")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    import_btn = self._action_btn(
        "导入自定义插件", theme.accent, QStyle.StandardPixmap.SP_DialogOpenButton
    )
    import_btn.clicked.connect(self._on_import_plugin)
    layout.addWidget(import_btn)
    return widget


def _make_plugin_list(self) -> QWidget:
    theme = self._theme
    widget = QFrame()
    widget.setObjectName("PluginListPanel")
    widget.setStyleSheet(
        f"""
            QFrame#PluginListPanel {{
                background: {theme.surface};
                border: 1px solid {theme.border};
                border-radius: 8px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)

    title_row = QHBoxLayout()
    title = QLabel("已安装插件")
    title.setStyleSheet(f"color: {theme.primary_text}; font-size: 13px; font-weight: 600;")
    title_row.addWidget(title)
    title_row.addStretch()
    self._inst_count = QLabel("0 个")
    self._inst_count.setStyleSheet(
        f"color: {theme.accent}; font-size: 11px; font-weight: 600;"
    )
    title_row.addWidget(self._inst_count)
    layout.addLayout(title_row)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
                background: {theme.border};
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
    theme = self._theme
    widget = QFrame()
    widget.setObjectName("DetailPanel")
    widget.setStyleSheet(
        f"""
            QFrame#DetailPanel {{
                background: {theme.surface};
                border: 1px solid {theme.border};
                border-radius: 8px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(12)

    self._empty_detail = QLabel("← 从左侧选择插件查看详情")
    self._empty_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._empty_detail.setStyleSheet(f"color: {theme.dim_text}; font-size: 13px;")
    layout.addWidget(self._empty_detail, 1)

    self._detail_scroll = QScrollArea()
    self._detail_scroll.setWidgetResizable(True)
    self._detail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    self._detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
    self._detail_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
    self._detail_scroll.setVisible(False)

    self._detail_content = QWidget()
    self._detail_content.setStyleSheet("background: transparent;")
    detail_layout = QVBoxLayout(self._detail_content)
    detail_layout.setContentsMargins(0, 0, 0, 0)
    detail_layout.setSpacing(12)

    title_row = QHBoxLayout()
    self._d_icon = QLabel()
    self._d_icon.setFixedSize(48, 48)
    self._d_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    detail_icon_background = theme.rgba(theme.accent, theme.subtle_opacity)
    self._d_icon.setStyleSheet(
        f"background: {detail_icon_background}; border-radius: 8px; font-size: 24px;"
    )
    title_row.addWidget(self._d_icon)
    tc = QVBoxLayout()
    tc.setSpacing(2)
    self._d_name = QLabel()
    self._d_name.setStyleSheet(
        f"color: {theme.primary_text}; font-size: 16px; font-weight: 700;"
    )
    tc.addWidget(self._d_name)
    self._d_meta = QLabel()
    self._d_meta.setStyleSheet(f"color: {theme.muted_text}; font-size: 11px;")
    tc.addWidget(self._d_meta)
    title_row.addLayout(tc, 1)
    self._runtime_status = QLabel("未运行")
    self._runtime_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._runtime_status.setMinimumWidth(86)
    status_background = theme.rgba(theme.muted_text, theme.subtle_opacity)
    status_border = theme.rgba(theme.muted_text, theme.border_opacity)
    self._runtime_status.setStyleSheet(
        f"color: {theme.muted_text}; background: {status_background}; "
        f"border: 1px solid {status_border}; border-radius: 7px; padding: 5px 9px;"
    )
    title_row.addWidget(self._runtime_status)
    detail_layout.addLayout(title_row)

    self._d_sep = QFrame()
    self._d_sep.setFixedHeight(1)
    self._d_sep.setStyleSheet(f"background: {theme.border};")
    detail_layout.addWidget(self._d_sep)

    self._d_desc = QTextEdit()
    self._d_desc.setReadOnly(True)
    self._d_desc.setMaximumHeight(100)
    self._d_desc.setStyleSheet(
        f"""
            QTextEdit {{
                background: {theme.background};
                border: 1px solid {theme.border};
                border-radius: 8px;
                color: {theme.primary_text};
                font-size: 12px;
                padding: 6px;
            }}
        """
    )
    detail_layout.addWidget(self._d_desc)

    dep_lbl = QLabel("依赖库")
    dep_lbl.setStyleSheet(
        f"color: {theme.muted_text}; font-size: 10px; font-weight: bold; letter-spacing: 0.8px;"
    )
    detail_layout.addWidget(dep_lbl)
    self._d_deps = QLabel()
    self._d_deps.setStyleSheet(f"color: {theme.primary_text}; font-size: 12px;")
    self._d_deps.setWordWrap(True)
    detail_layout.addWidget(self._d_deps)

    self._dep_check_lbl = QLabel("")
    self._dep_check_lbl.setWordWrap(True)
    self._dep_check_lbl.setStyleSheet(f"color: {theme.warning}; font-size: 11px;")
    detail_layout.addWidget(self._dep_check_lbl)

    self._tts_settings = TTSSettingsWidget(self._config, theme=theme)
    self._gesture_settings = GestureSettingsWidget(self._config, theme=theme)
    self._voice_settings = VoiceAssistantSettingsWidget(self._config, theme=theme)
    for settings_widget in (
        self._tts_settings,
        self._gesture_settings,
        self._voice_settings,
    ):
        settings_widget.setVisible(False)
        detail_layout.addWidget(settings_widget)

    log_lbl = QLabel("运行日志")
    log_lbl.setStyleSheet(
        f"color: {theme.muted_text}; font-size: 10px; font-weight: bold; letter-spacing: 0.8px;"
    )
    detail_layout.addWidget(log_lbl)
    self._d_log = QTextEdit()
    self._d_log.setReadOnly(True)
    self._d_log.setStyleSheet(
        f"""
            QTextEdit {{
                background: {theme.background};
                border: 1px solid {theme.border};
                border-radius: 8px;
                color: {theme.primary_text};
                font-size: 11px;
            font-family: 'Cascadia Code', 'Consolas', 'Courier New';
            }}
        """
    )
    detail_layout.addWidget(self._d_log, 1)

    btn_row = QHBoxLayout()
    self._start_btn = self._action_btn(
        "启动插件", theme.success, QStyle.StandardPixmap.SP_MediaPlay
    )
    self._start_btn.clicked.connect(self._on_start_plugin)
    self._stop_btn = self._action_btn(
        "停止插件", theme.error, QStyle.StandardPixmap.SP_MediaStop
    )
    self._stop_btn.clicked.connect(self._on_stop_plugin)
    self._check_dep_btn = self._action_btn(
        "检查依赖", theme.warning, QStyle.StandardPixmap.SP_DialogApplyButton
    )
    self._check_dep_btn.clicked.connect(self._on_check_deps)
    self._open_managed_btn = self._action_btn(
        "打开管理页", theme.accent, QStyle.StandardPixmap.SP_ArrowForward
    )
    self._open_managed_btn.clicked.connect(self._on_open_managed_page)
    btn_row.addWidget(self._start_btn)
    btn_row.addWidget(self._stop_btn)
    btn_row.addWidget(self._check_dep_btn)
    btn_row.addWidget(self._open_managed_btn)
    btn_row.addStretch()
    detail_layout.addLayout(btn_row)

    self._detail_scroll.setWidget(self._detail_content)
    layout.addWidget(self._detail_scroll, 1)
    return widget


def _action_btn(
    self,
    text: str,
    color: str,
    standard_icon: QStyle.StandardPixmap | None = None,
) -> QPushButton:
    theme = self._theme
    background = theme.rgba(color, theme.tint_opacity)
    border = theme.rgba(color, theme.border_opacity)
    hover_background = theme.rgba(color, theme.hover_opacity)
    btn = QPushButton(text)
    if standard_icon is not None:
        btn.setIcon(self.style().standardIcon(standard_icon))
    btn.setMinimumHeight(32)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"""
            QPushButton {{
                background: {background};
                border: 1px solid {border};
                border-radius: 7px;
                color: {color};
                font-size: 12px; font-weight: 600;
                padding: 4px 12px;
            }}
            QPushButton:hover {{
                background: {hover_background};
                border: 1px solid {color};
            }}
            QPushButton:disabled {{
                color: {theme.dim_text};
                background: transparent;
                border-color: {theme.border};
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
