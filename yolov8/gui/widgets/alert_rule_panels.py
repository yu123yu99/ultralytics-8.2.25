#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alert rule page panel builders extracted from AlertRulePage."""

from __future__ import annotations

from PySide6.QtCore import QDateTime, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDateTimeEdit,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_ORANGE = "#F97316"


def _make_rule_panel(self) -> QWidget:
    w = QFrame()
    w.setObjectName("RulePanel")
    w.setStyleSheet(
        f"""
            QFrame#RulePanel {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(w)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(10)

    toolbar = QHBoxLayout()
    title_lbl = QLabel("规则列表")
    title_lbl.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
    )
    toolbar.addWidget(title_lbl)
    toolbar.addStretch()

    for text, color, slot in [
        ("+ 新建", _SUCCESS, self._on_add_rule),
        ("✎ 编辑", _CYAN, self._on_edit_rule),
        ("✕ 删除", _ERROR, self._on_delete_rule),
    ]:
        btn = self._btn(text, color)
        btn.clicked.connect(slot)
        toolbar.addWidget(btn)

    layout.addLayout(toolbar)

    self._rule_table = QTableWidget()
    self._rule_table.setColumnCount(5)
    self._rule_table.setHorizontalHeaderLabels(
        ["启用", "规则名称", "检测类名", "最低置信", "冷却(s)"]
    )
    self._rule_table.horizontalHeader().setSectionResizeMode(
        1, QHeaderView.ResizeMode.Stretch
    )
    for c in (0, 2, 3, 4):
        self._rule_table.horizontalHeader().setSectionResizeMode(
            c, QHeaderView.ResizeMode.ResizeToContents
        )
    self._rule_table.setAlternatingRowColors(True)
    self._rule_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._rule_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    self._rule_table.setStyleSheet(
        f"""
            QTableWidget {{
                background: {_BG_PRIMARY};
                color: {_TEXT_PRIMARY};
                border: none;
                font-size: 12px;
            }}
            QHeaderView::section {{
                background: {_BG_SURFACE};
                color: {_TEXT_MUTED};
                border: none;
                padding: 5px;
                font-size: 10px;
            }}
            QTableWidget::item:alternate {{ background: #0D1120; }}
            QTableWidget::item:selected  {{ background: #1A2035; }}
        """
    )
    layout.addWidget(self._rule_table, 1)

    op_row = QHBoxLayout()
    save_btn = self._btn("保存规则到文件", _WARN)
    save_btn.clicked.connect(self._on_save_rules)
    op_row.addWidget(save_btn)
    op_row.addStretch()

    enable_all = self._btn("全部启用", _SUCCESS)
    enable_all.clicked.connect(lambda: self._toggle_all(True))
    disable_all = self._btn("全部禁用", _TEXT_MUTED)
    disable_all.clicked.connect(lambda: self._toggle_all(False))
    op_row.addWidget(enable_all)
    op_row.addWidget(disable_all)
    layout.addLayout(op_row)

    test_box = QGroupBox("规则测试（模拟检测输入）")
    test_box.setStyleSheet(
        f"""
            QGroupBox {{
                color: {_TEXT_MUTED};
                border: 1px solid {_BORDER};
                border-radius: 6px;
                margin-top: 6px;
                padding: 8px;
                font-size: 10px;
            }}
        """
    )
    tl = QVBoxLayout(test_box)
    tl.setSpacing(6)
    row = QHBoxLayout()
    self._test_class = QLineEdit()
    self._test_class.setPlaceholderText("类名（如 no_helmet）")
    self._test_class.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; font-size:11px; padding:3px 6px;"
    )
    self._test_conf = QDoubleSpinBox()
    self._test_conf.setRange(0.0, 1.0)
    self._test_conf.setValue(get_gui_float_default("alert_rules.test_conf"))
    self._test_conf.setSingleStep(get_gui_float_default("alert_rules.conf_step"))
    self._test_conf.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY};"
    )
    test_btn = self._btn("模拟触发", _ORANGE)
    test_btn.clicked.connect(self._on_test_rule)
    replay_btn = self._btn("历史仿真回放", _CYAN)
    replay_btn.clicked.connect(self._on_replay_simulation)
    self._replay_ticket_btn = self._btn("保存为复盘工单", _WARN)
    self._replay_ticket_btn.clicked.connect(self._on_save_replay_ticket)
    self._replay_active_learning_btn = self._btn("误报送主动学习池", _SUCCESS)
    self._replay_active_learning_btn.clicked.connect(self._on_push_replay_false_positive)
    row.addWidget(QLabel("类名:"))
    row.addWidget(self._test_class, 1)
    row.addWidget(QLabel("置信度:"))
    row.addWidget(self._test_conf)
    row.addWidget(test_btn)
    row.addWidget(replay_btn)
    row.addWidget(self._replay_ticket_btn)
    row.addWidget(self._replay_active_learning_btn)
    tl.addLayout(row)

    filter_row = QHBoxLayout()
    filter_row.addWidget(QLabel("开始:"))
    self._replay_start_edit = QDateTimeEdit(
        QDateTime.currentDateTime().addDays(-get_gui_int_default("alert_rules.replay_lookback_days"))
    )
    self._replay_start_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
    self._replay_start_edit.setCalendarPopup(True)
    self._replay_start_edit.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; padding:3px 6px;"
    )
    filter_row.addWidget(self._replay_start_edit)

    filter_row.addWidget(QLabel("结束:"))
    self._replay_end_edit = QDateTimeEdit(QDateTime.currentDateTime())
    self._replay_end_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
    self._replay_end_edit.setCalendarPopup(True)
    self._replay_end_edit.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; padding:3px 6px;"
    )
    filter_row.addWidget(self._replay_end_edit)

    self._replay_camera_combo = QComboBox()
    self._replay_camera_combo.setEditable(True)
    self._replay_camera_combo.addItem("全部摄像头", userData="")
    self._replay_camera_combo.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; padding:3px 6px;"
    )
    filter_row.addWidget(self._replay_camera_combo)

    self._replay_rule_combo = QComboBox()
    self._replay_rule_combo.setEditable(True)
    self._replay_rule_combo.addItem("全部规则", userData="")
    self._replay_rule_combo.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; padding:3px 6px;"
    )
    filter_row.addWidget(self._replay_rule_combo)

    self._replay_ticket_edit = QLineEdit()
    self._replay_ticket_edit.setPlaceholderText("工单号(可选)")
    self._replay_ticket_edit.setStyleSheet(
        f"background:{_BG_PRIMARY}; border:1px solid {_BORDER}; "
        f"border-radius:5px; color:{_TEXT_PRIMARY}; font-size:11px; padding:3px 6px;"
    )
    filter_row.addWidget(self._replay_ticket_edit)
    tl.addLayout(filter_row)
    layout.addWidget(test_box)

    return w


def _make_event_panel(self) -> QWidget:
    w = QFrame()
    w.setObjectName("EventPanel")
    w.setStyleSheet(
        f"""
            QFrame#EventPanel {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QVBoxLayout(w)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(8)

    hdr = QHBoxLayout()
    title = QLabel("实时报警事件流")
    title.setStyleSheet(
        f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
    )
    hdr.addWidget(title)
    hdr.addStretch()
    clear_btn = QPushButton("清除记录")
    clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    clear_btn.setStyleSheet(
        f"""
            QPushButton {{
                background: transparent;
                border: 1px solid {_BORDER};
                border-radius: 6px;
                color: {_TEXT_MUTED};
                font-size: 11px;
                padding: 4px 10px;
            }}
            QPushButton:hover {{ border-color: {_CYAN}; color: {_CYAN}; }}
        """
    )
    clear_btn.clicked.connect(self._clear_events)
    apply_action_button_metrics(clear_btn)
    hdr.addWidget(clear_btn)
    layout.addLayout(hdr)

    self._event_log = QTextEdit()
    self._event_log.setReadOnly(True)
    self._event_log.setStyleSheet(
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
    layout.addWidget(self._event_log, 1)

    stats = QHBoxLayout()
    self._stat_total = self._stat_card("总报警次数", "0", _ORANGE)
    self._stat_active = self._stat_card("活跃规则数", "0", _CYAN)
    self._stat_last = self._stat_card("最近触发", "—", _WARN)
    for s in (self._stat_total, self._stat_active, self._stat_last):
        stats.addWidget(s, 1)
    layout.addLayout(stats)

    return w


def _stat_card(self, title: str, value: str, color: str) -> QFrame:
    f = QFrame()
    f.setStyleSheet(
        f"""
            QFrame {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 8px;
            }}
        """
    )
    l = QVBoxLayout(f)
    l.setContentsMargins(10, 8, 10, 8)
    l.setSpacing(2)
    t = QLabel(title)
    t.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
    l.addWidget(t)
    v = QLabel(value)
    v.setStyleSheet(f"color: {color}; font-size: 20px; font-weight: 700;")
    l.addWidget(v)
    f._val_lbl = v
    return f


def _btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    apply_action_button_metrics(btn)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"""
            QPushButton {{
                background: {color}22;
                border: 1px solid {color}55;
                border-radius: 6px;
                color: {color};
                font-size: 11px; font-weight: 600;
                padding: 3px 10px;
            }}
            QPushButton:hover {{
                background: {color}33;
                border: 1px solid {color};
            }}
        """
    )
    return btn


def install_alert_rule_page_panels(alert_rule_page_cls) -> None:
    for fn in [_make_rule_panel, _make_event_panel, _stat_card, _btn]:
        setattr(alert_rule_page_cls, fn.__name__, fn)


__all__ = ["install_alert_rule_page_panels"]
