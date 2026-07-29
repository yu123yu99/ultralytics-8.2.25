#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from FlywheelPage."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.flywheel_page_helpers import _FlowDiagram, _StatCard
from yolov8.gui.widgets.ui_components import action_button


def _setup_ui(self) -> None:
    self.setObjectName("AIWorkspacePage")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())
    root.addWidget(self._make_flow_section())
    root.addWidget(self._make_stats_row())

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setObjectName("AISplitter")
    splitter.setHandleWidth(4)
    splitter.addWidget(self._make_control_panel())
    splitter.addWidget(self._make_history_panel())
    splitter.setSizes([300, 850])
    root.addWidget(splitter, 1)

    self._status = QLabel("就绪 — 数据飞轮未运行")
    self._status.setObjectName("AIStatusLabel")
    root.addWidget(self._status)


def _make_header(self) -> QWidget:
    widget = QWidget()
    widget.setObjectName("AIPageHeader")
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon_lbl = QLabel("↻")
    icon_lbl.setObjectName("AIHeaderIcon")
    icon_lbl.setFixedSize(36, 36)
    icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(icon_lbl)

    col = QVBoxLayout()
    col.setSpacing(2)
    title = QLabel("特斯拉级数据飞轮调度看板")
    title.setObjectName("AIPageTitle")
    col.addWidget(title)
    sub = QLabel("自动化难样本挖掘 → 伪标注 → 质量门验证 → 触发重训的全闭环引擎")
    sub.setObjectName("AIPageSubtitle")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    self._running_badge = QLabel("● 空闲")
    self._running_badge.setObjectName("AISecondaryText")
    layout.addWidget(self._running_badge)
    return widget


def _make_flow_section(self) -> QWidget:
    widget = QFrame()
    widget.setObjectName("AISurfacePanel")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(4)
    lbl = QLabel("执行流水线")
    lbl.setObjectName("AISectionTitle")
    layout.addWidget(lbl)
    self._flow_diagram = _FlowDiagram()
    layout.addWidget(self._flow_diagram)
    return widget


def _make_stats_row(self) -> QWidget:
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)

    self._card_sampled = _StatCard("本轮挖掘", "—", "张", "primary")
    self._card_labeled = _StatCard("已标注", "—", "张", "success")
    self._card_passed = _StatCard("入库通过", "—", "张", "warning")
    self._card_ft = _StatCard("重训任务", "—", "个", "info")

    for card in (
        self._card_sampled,
        self._card_labeled,
        self._card_passed,
        self._card_ft,
    ):
        layout.addWidget(card, 1)
    return widget


def _make_control_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("AIControlPanel")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(12)

    layout.addWidget(self._section("候选图片目录"))
    self._cand_lbl = QLabel("未选择")
    self._cand_lbl.setObjectName("AISecondaryText")
    self._cand_lbl.setWordWrap(True)
    layout.addWidget(self._cand_lbl)

    cand_btn = self._btn("选择候选目录", "secondary")
    cand_btn.clicked.connect(self._on_pick_candidate)
    layout.addWidget(cand_btn)

    layout.addWidget(self._sep())
    layout.addWidget(self._section("输出数据集目录"))
    self._out_lbl = QLabel("未选择")
    self._out_lbl.setObjectName("AISecondaryText")
    self._out_lbl.setWordWrap(True)
    layout.addWidget(self._out_lbl)

    out_btn = self._btn("选择输出目录", "secondary")
    out_btn.clicked.connect(self._on_pick_output)
    layout.addWidget(out_btn)

    layout.addWidget(self._sep())
    layout.addWidget(self._section("采样策略"))
    self._strategy_combo = QComboBox()
    self._strategy_combo.addItems(
        [
            "uncertainty（不确定性采样）",
            "diversity（多样性采样）",
            "hybrid（混合）",
        ]
    )
    layout.addWidget(self._strategy_combo)

    layout.addWidget(self._sep())

    self._start_btn = self._btn("启动数据飞轮", "primary")
    self._start_btn.clicked.connect(self._on_start_flywheel)
    layout.addWidget(self._start_btn)

    self._stop_btn = self._btn("终止运行", "danger")
    self._stop_btn.setEnabled(False)
    self._stop_btn.clicked.connect(self._on_stop_flywheel)
    layout.addWidget(self._stop_btn)

    self._progress = QProgressBar()
    self._progress.setObjectName("AIProgress")
    self._progress.setProperty("tone", "primary")
    self._progress.setRange(0, 0)
    self._progress.setVisible(False)
    self._progress.setFixedHeight(4)
    layout.addWidget(self._progress)

    layout.addWidget(self._sep())
    layout.addWidget(self._section("实时日志"))
    self._log = QTextEdit()
    self._log.setReadOnly(True)
    self._log.setObjectName("AITextEdit")
    layout.addWidget(self._log, 1)
    return panel


def _make_history_panel(self) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    title_row = QHBoxLayout()
    self._hist_title = QLabel("历史运行记录")
    self._hist_title.setObjectName("AISectionTitle")
    title_row.addWidget(self._hist_title)
    title_row.addStretch()

    refresh_btn = action_button("刷新", role="secondary")
    refresh_btn.clicked.connect(self._load_history)
    title_row.addWidget(refresh_btn)
    layout.addLayout(title_row)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setObjectName("AIResultScroll")

    self._hist_container = QWidget()
    self._hist_container.setObjectName("AIResultSurface")
    self._hist_layout = QVBoxLayout(self._hist_container)
    self._hist_layout.setContentsMargins(12, 12, 12, 12)
    self._hist_layout.setSpacing(8)
    self._hist_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

    self._empty_hist = QLabel("暂无历史记录")
    self._empty_hist.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._empty_hist.setObjectName("AIDimText")
    self._hist_layout.addWidget(self._empty_hist)

    scroll.setWidget(self._hist_container)
    layout.addWidget(scroll, 1)
    return container


def _section(self, text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("AISectionTitle")
    return lbl


def _sep(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("AISeparator")
    frame.setFixedHeight(1)
    return frame


def _btn(self, text: str, role: str) -> QPushButton:
    return action_button(text, role=role)


def _refresh_history(self) -> None:
    for index in reversed(range(self._hist_layout.count())):
        item = self._hist_layout.itemAt(index)
        if item and item.widget():
            item.widget().deleteLater()

    if not self._history:
        self._hist_layout.addWidget(self._empty_hist)
        self._hist_title.setText("历史运行记录")
        return

    self._empty_hist.setParent(None)
    self._hist_title.setText(f"历史运行记录 ({len(self._history)} 次)")

    for report in self._history:
        self._hist_layout.addWidget(self._make_hist_card(report))

    self._hist_layout.addStretch()


def _make_hist_card(self, report: dict) -> QFrame:
    card = QFrame()
    card.setObjectName("AIHistoryCard")
    layout = QHBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(16)

    step1 = report.get("step1_mining", {})
    step3 = report.get("step3_validation", {})
    step4 = report.get("step4_finetune", {})
    elapsed = report.get("elapsed_sec", 0)
    started = report.get("started_at", "")
    time_str = started[:16].replace("T", " ") if started else "未知时间"

    col = QVBoxLayout()
    col.setSpacing(2)
    title = QLabel(f"飞轮运行 @ {time_str}")
    title.setObjectName("AISectionTitle")
    col.addWidget(title)
    sub = QLabel(
        f"挖掘 {step1.get('sampled_hard', 0)}张  入库 {step3.get('passed', 0)}张  耗时 {elapsed:.0f}s"
    )
    sub.setObjectName("AISecondaryText")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    if step4.get("triggered"):
        badge = QLabel("重训 ✓")
        badge.setObjectName("StatusSuccessLabel")
        layout.addWidget(badge)

    return card


def install_flywheel_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._make_flow_section = _make_flow_section
    page_cls._make_stats_row = _make_stats_row
    page_cls._make_control_panel = _make_control_panel
    page_cls._make_history_panel = _make_history_panel
    page_cls._section = _section
    page_cls._sep = _sep
    page_cls._btn = _btn
    page_cls._refresh_history = _refresh_history
    page_cls._make_hist_card = _make_hist_card


__all__ = [
    "_btn",
    "_make_control_panel",
    "_make_flow_section",
    "_make_header",
    "_make_hist_card",
    "_make_history_panel",
    "_make_stats_row",
    "_refresh_history",
    "_section",
    "_sep",
    "_setup_ui",
    "install_flywheel_page_sections",
]
