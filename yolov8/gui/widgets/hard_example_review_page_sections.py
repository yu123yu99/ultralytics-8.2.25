#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from HardExampleReviewPage."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.hard_example_review_helpers import _AnnotatedImageView

_BG_PRIMARY = "#0A0E1A"
_BG_CARD = "#0F1629"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_ERROR = "#EF4444"
_WARN = "#F59E0B"
_INDIGO = "#6366F1"


def _setup_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    root.addWidget(self._make_header())
    root.addWidget(self._make_progress_bar())

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")
    splitter.addWidget(self._make_list_panel())
    splitter.addWidget(self._make_viewer_panel())
    splitter.setSizes([260, 900])
    root.addWidget(splitter, 1)

    root.addWidget(self._make_weather_filter_panel())
    root.addWidget(self._make_action_bar())

    self._status = QLabel("准备就绪 — 请选择扫描目录")
    self._status.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 10px; padding: 2px 6px;"
    )
    root.addWidget(self._status)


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
    layout.setContentsMargins(14, 10, 14, 10)
    layout.setSpacing(12)

    icon = QLabel("🔬")
    icon.setStyleSheet("font-size: 22px;")
    layout.addWidget(icon)

    title_col = QVBoxLayout()
    title_col.setSpacing(2)
    title = QLabel("AI 难样本人工复核工作站")
    title.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 14px; font-weight: 700;"
    )
    title_col.addWidget(title)
    subtitle = QLabel("置信度最低的困难样本 → 人工审核 → 自动送入增量训练，实现模型自进化")
    subtitle.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    title_col.addWidget(subtitle)
    layout.addLayout(title_col, 1)

    btn_scan = self._btn("📂 选择样本目录", _CYAN)
    btn_scan.clicked.connect(self._on_pick_scan_dir)
    layout.addWidget(btn_scan)

    btn_out = self._btn("📁 选择输出目录", _SUCCESS)
    btn_out.clicked.connect(self._on_pick_output_dir)
    layout.addWidget(btn_out)

    btn_pool = self._btn("打开待复核样本池", _WARN)
    btn_pool.clicked.connect(self._on_open_active_learning_pool)
    layout.addWidget(btn_pool)

    btn_manifest = self._btn("导出样本清单", _INDIGO)
    btn_manifest.clicked.connect(self._on_export_active_learning_manifest)
    layout.addWidget(btn_manifest)

    self._dir_lbl = QLabel("未选择目录")
    self._dir_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    layout.addWidget(self._dir_lbl)
    self._pool_filter_combo = QComboBox()
    self._pool_filter_combo.addItem("样本池: 全部", userData="all")
    self._pool_filter_combo.addItem("样本池: 待复核", userData="待复核")
    self._pool_filter_combo.addItem("样本池: 已采纳", userData="已采纳")
    self._pool_filter_combo.addItem("样本池: 已忽略", userData="已忽略")
    self._pool_filter_combo.addItem("样本池: 已送训练", userData="已送训练")
    self._pool_filter_combo.setStyleSheet(
        f"""
            QComboBox {{
                background: {_BG_PRIMARY};
                color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 11px;
                min-width: 128px;
            }}
            QComboBox::drop-down {{ border: none; }}
        """
    )
    self._pool_filter_combo.currentIndexChanged.connect(self._on_active_pool_filter_changed)
    layout.addWidget(self._pool_filter_combo)

    btn_pool_refresh = self._btn("刷新样本池", _TEXT_MUTED)
    btn_pool_refresh.clicked.connect(self._on_refresh_active_learning_pool)
    layout.addWidget(btn_pool_refresh)

    self._pool_summary_lbl = QLabel("样本池未加载")
    self._pool_summary_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    layout.addWidget(self._pool_summary_lbl)
    return widget


def _make_progress_bar(self) -> QWidget:
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    for attr, label, color in (
        ("_stat_total", "总计", _TEXT_MUTED),
        ("_stat_pending", "待审", _WARN),
        ("_stat_approved", "已通过", _SUCCESS),
        ("_stat_rejected", "已拒绝", _ERROR),
    ):
        card = QFrame()
        card.setStyleSheet(
            f"""
                QFrame {{
                    background: {_BG_SURFACE};
                    border: 1px solid {_BORDER};
                    border-radius: 8px;
                }}
            """
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 6, 12, 6)
        card_layout.setSpacing(2)
        label_title = QLabel(label)
        label_title.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
        card_layout.addWidget(label_title)
        label_value = QLabel("—")
        label_value.setStyleSheet(
            f"color: {color}; font-size: 20px; font-weight: 700;"
        )
        card_layout.addWidget(label_value)
        setattr(self, attr, label_value)
        layout.addWidget(card, 1)

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setValue(0)
    self._progress.setFixedHeight(5)
    self._progress.setStyleSheet(
        f"""
            QProgressBar {{ background: {_BG_SURFACE}; border: none; border-radius: 2px; }}
            QProgressBar::chunk {{ background: {_SUCCESS}; border-radius: 2px; }}
        """
    )
    layout.addWidget(self._progress, 2)
    return widget


def _make_list_panel(self) -> QWidget:
    widget = QFrame()
    widget.setStyleSheet(
        f"""
            QFrame {{
                background: {_BG_CARD};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)

    label = QLabel("🗂 样本列表")
    label.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px; font-weight: bold;")
    layout.addWidget(label)
    tool_row = QHBoxLayout()
    tool_row.setContentsMargins(0, 0, 0, 0)
    tool_row.setSpacing(6)
    self._selection_summary_lbl = QLabel("已选 0 / 0")
    self._selection_summary_lbl.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px;")
    tool_row.addWidget(self._selection_summary_lbl)
    tool_row.addStretch()
    self._btn_select_all_visible = self._btn("全选可见", _TEXT_MUTED)
    self._btn_select_all_visible.setFixedWidth(96)
    self._btn_select_all_visible.clicked.connect(self._on_select_all_visible)
    tool_row.addWidget(self._btn_select_all_visible)
    self._btn_clear_selection = self._btn("清空选择", _TEXT_MUTED)
    self._btn_clear_selection.setFixedWidth(96)
    self._btn_clear_selection.clicked.connect(self._on_clear_sample_selection)
    tool_row.addWidget(self._btn_clear_selection)
    layout.addLayout(tool_row)
    batch_row = QHBoxLayout()
    batch_row.setContentsMargins(0, 0, 0, 0)
    batch_row.setSpacing(6)
    self._btn_batch_approve = self._btn("批量采纳", _SUCCESS)
    self._btn_batch_approve.setFixedWidth(96)
    self._btn_batch_approve.clicked.connect(self._on_batch_approve)
    batch_row.addWidget(self._btn_batch_approve)
    self._btn_batch_reject = self._btn("批量忽略", _ERROR)
    self._btn_batch_reject.setFixedWidth(96)
    self._btn_batch_reject.clicked.connect(self._on_batch_reject)
    batch_row.addWidget(self._btn_batch_reject)
    self._btn_batch_restore = self._btn("批量恢复", _WARN)
    self._btn_batch_restore.setFixedWidth(96)
    self._btn_batch_restore.clicked.connect(self._on_batch_restore_pending)
    batch_row.addWidget(self._btn_batch_restore)
    batch_row.addStretch()
    layout.addLayout(batch_row)

    self._list_widget = QListWidget()
    self._list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    self._list_widget.setStyleSheet(
        f"""
            QListWidget {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 6px;
                color: {_TEXT_PRIMARY};
                font-size: 11px;
            }}
            QListWidget::item {{ padding: 6px 8px; border-bottom: 1px solid {_BORDER}; }}
            QListWidget::item:selected {{ background: rgba(0,229,255,0.12); color: {_CYAN}; }}
            QScrollBar:vertical {{ width: 4px; background: transparent; }}
            QScrollBar::handle:vertical {{ background: {_BORDER}; border-radius: 2px; }}
        """
    )
    self._list_widget.currentRowChanged.connect(self._on_select_sample)
    self._list_widget.itemSelectionChanged.connect(self._on_sample_selection_changed)
    layout.addWidget(self._list_widget, 1)
    return widget


def _make_viewer_panel(self) -> QWidget:
    widget = QFrame()
    widget.setStyleSheet(
        f"""
            QFrame {{
                background: {_BG_CARD};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    self._sample_title = QLabel("选择左侧样本开始复核")
    self._sample_title.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
    )
    layout.addWidget(self._sample_title)

    self._img_view = _AnnotatedImageView()
    layout.addWidget(self._img_view, 1)

    hint = QLabel("快捷键：← 上一张  → 下一张  A = 通过  D = 拒绝")
    hint.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px; text-align: center;")
    hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(hint)
    return widget


def _make_weather_filter_panel(self) -> QWidget:
    """构建气象滤镜增强面板。"""
    box = QGroupBox("🌧 气象滤镜增强（阶段二：极端天气难例生成）")
    box.setStyleSheet(
        f"""
            QGroupBox {{
                background: {_BG_CARD};
                border: 1px solid {_BORDER};
                border-radius: 8px;
                margin-top: 8px;
                padding: 10px;
                color: {_TEXT_MUTED};
                font-size: 11px;
                font-weight: 600;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                color: {_WARN};
            }}
        """
    )
    root_layout = QVBoxLayout(box)
    root_layout.setSpacing(8)

    desc = QLabel(
        "💡 对已选目录的难例图片施加极端气象滤镜（大雾 / 暴雨 / 低对比度 / 运动模糊），"
        "生成增强样本后可直接送入增量微调，无需手动运行脚本。"
    )
    desc.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    desc.setWordWrap(True)
    root_layout.addWidget(desc)

    ctrl_layout = QHBoxLayout()
    ctrl_layout.setSpacing(12)

    ctrl_layout.addWidget(QLabel("增强策略:"))
    self._weather_strategy = QComboBox()
    self._weather_strategy.addItems(
        [
            "aggressive  (大雾+暴雨+ISOnoise+遮挡，推荐)",
            "moderate    (旋转+运动模糊+随机阴影)",
            "light       (色彩抖动+基础噪声)",
        ]
    )
    self._weather_strategy.setStyleSheet(
        f"""
            QComboBox {{
                background: {_BG_PRIMARY}; color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER}; border-radius: 4px;
                padding: 2px 8px; font-size: 11px; min-width: 260px;
            }}
            QComboBox::drop-down {{ border: none; }}
            QComboBox QAbstractItemView {{
                background: {_BG_CARD}; color: {_TEXT_PRIMARY};
                selection-background-color: {_BORDER};
            }}
        """
    )
    ctrl_layout.addWidget(self._weather_strategy)

    ctrl_layout.addWidget(QLabel("每张生成:  ×"))
    self._weather_copies = QSpinBox()
    self._weather_copies.setRange(1, 50)
    self._weather_copies.setValue(5)
    self._weather_copies.setSuffix(" 张")
    self._weather_copies.setStyleSheet(
        f"""
            QSpinBox {{
                background: {_BG_PRIMARY}; color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER}; border-radius: 4px;
                padding: 2px 4px; font-size: 11px; width: 70px;
            }}
        """
    )
    ctrl_layout.addWidget(self._weather_copies)

    ctrl_layout.addWidget(QLabel("输出至:"))
    self._weather_out_lbl = QLabel("（与样本目录同级 /weather_aug/）")
    self._weather_out_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    ctrl_layout.addWidget(self._weather_out_lbl, 1)

    btn_pick_out = self._btn("📁", _TEXT_MUTED)
    btn_pick_out.setFixedWidth(36)
    btn_pick_out.setToolTip("自定义输出目录")
    btn_pick_out.clicked.connect(self._on_pick_weather_output)
    ctrl_layout.addWidget(btn_pick_out)
    root_layout.addLayout(ctrl_layout)

    prog_row = QHBoxLayout()
    self._weather_progress = QProgressBar()
    self._weather_progress.setRange(0, 100)
    self._weather_progress.setValue(0)
    self._weather_progress.setFixedHeight(5)
    self._weather_progress.setStyleSheet(
        f"""
            QProgressBar {{ background: {_BG_SURFACE}; border: none; border-radius: 2px; }}
            QProgressBar::chunk {{ background: {_WARN}; border-radius: 2px; }}
        """
    )
    prog_row.addWidget(self._weather_progress, 1)

    self._weather_log_lbl = QLabel("就绪")
    self._weather_log_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    self._weather_log_lbl.setFixedWidth(300)
    prog_row.addWidget(self._weather_log_lbl)

    self._btn_weather_run = self._btn("⚡ 执行气象增强", _WARN)
    self._btn_weather_run.setFixedWidth(130)
    self._btn_weather_run.clicked.connect(self._on_run_weather_aug)
    prog_row.addWidget(self._btn_weather_run)
    root_layout.addLayout(prog_row)

    self._weather_output_dir: Optional[str] = None
    return box


def _make_action_bar(self) -> QWidget:
    widget = QFrame()
    widget.setStyleSheet(
        f"""
            QFrame {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 8px;
            }}
        """
    )
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(12, 8, 12, 8)
    layout.setSpacing(10)

    self._btn_prev = self._btn("◀ 上一张", _TEXT_MUTED)
    self._btn_prev.setFixedWidth(90)
    self._btn_prev.clicked.connect(self._on_prev)
    layout.addWidget(self._btn_prev)

    self._btn_reject = self._btn("✘  拒绝", _ERROR)
    self._btn_reject.setFixedWidth(110)
    self._btn_reject.clicked.connect(self._on_reject)
    layout.addWidget(self._btn_reject)

    self._btn_approve = self._btn("✅ 通 过", _SUCCESS)
    self._btn_approve.setFixedWidth(110)
    self._btn_approve.clicked.connect(self._on_approve)
    layout.addWidget(self._btn_approve)

    self._btn_next = self._btn("▶ 下一张", _TEXT_MUTED)
    self._btn_next.setFixedWidth(90)
    self._btn_next.clicked.connect(self._on_next)
    layout.addWidget(self._btn_next)

    self._btn_restore = self._btn("恢复待复核", _WARN)
    self._btn_restore.setFixedWidth(118)
    self._btn_restore.clicked.connect(self._on_restore_pending)
    layout.addWidget(self._btn_restore)

    layout.addStretch()

    self._btn_commit = self._btn("🚀 送入增量训练", _INDIGO)
    self._btn_commit.setEnabled(False)
    self._btn_commit.clicked.connect(self._on_commit)
    layout.addWidget(self._btn_commit)
    return widget


def _btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setMinimumHeight(32)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"""
            QPushButton {{
                background: {color}22;
                border: 1px solid {color}55;
                border-radius: 6px;
                color: {color};
                font-size: 12px; font-weight: 600;
                padding: 0 12px;
            }}
            QPushButton:hover {{
                background: {color}33;
                border: 1px solid {color};
            }}
            QPushButton:disabled {{
                background: #131B2E;
                border: 1px solid #1A2035;
                color: #374151;
            }}
        """
    )
    return btn


def install_hard_example_review_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._make_progress_bar = _make_progress_bar
    page_cls._make_list_panel = _make_list_panel
    page_cls._make_viewer_panel = _make_viewer_panel
    page_cls._make_weather_filter_panel = _make_weather_filter_panel
    page_cls._make_action_bar = _make_action_bar
    page_cls._btn = _btn


__all__ = [
    "_btn",
    "_make_action_bar",
    "_make_header",
    "_make_list_panel",
    "_make_progress_bar",
    "_make_viewer_panel",
    "_make_weather_filter_panel",
    "_setup_ui",
    "install_hard_example_review_page_sections",
]
