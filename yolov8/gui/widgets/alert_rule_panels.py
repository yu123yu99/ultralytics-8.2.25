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
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout

def _make_rule_panel(self) -> QWidget:
    w = QFrame()
    w.setObjectName("AlertRulePanel")
    layout = QVBoxLayout(w)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(10)

    toolbar = QHBoxLayout()
    title_lbl = QLabel("规则列表")
    title_lbl.setObjectName("SectionTitleNormalBold")
    toolbar.addWidget(title_lbl)
    toolbar.addStretch()

    for text, object_name, slot in [
        ("+ 新建", "BtnPrimary", self._on_add_rule),
        ("✎ 编辑", "BtnSecondary", self._on_edit_rule),
        ("✕ 删除", "BtnDanger", self._on_delete_rule),
    ]:
        btn = self._btn(text, object_name)
        btn.clicked.connect(slot)
        toolbar.addWidget(btn)

    layout.addLayout(toolbar)

    self._rule_table = QTableWidget()
    self._rule_table.setObjectName("AlertRuleTable")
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
    layout.addWidget(self._rule_table, 1)

    op_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    save_btn = self._btn("保存规则到文件", "BtnSecondary")
    save_btn.clicked.connect(self._on_save_rules)
    op_row.addWidget(save_btn)

    enable_all = self._btn("全部启用", "BtnPrimary")
    enable_all.clicked.connect(lambda: self._toggle_all(True))
    disable_all = self._btn("全部禁用", "BtnSecondary")
    disable_all.clicked.connect(lambda: self._toggle_all(False))
    op_row.addWidget(enable_all)
    op_row.addWidget(disable_all)
    layout.addLayout(op_row)

    test_box = QGroupBox("规则测试（模拟检测输入）")
    test_box.setObjectName("AlertRuleTestGroup")
    tl = QVBoxLayout(test_box)
    tl.setSpacing(6)
    row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._test_class = QLineEdit()
    self._test_class.setObjectName("AlertRuleFilterInput")
    self._test_class.setPlaceholderText("类名（如 no_helmet）")
    self._test_conf = QDoubleSpinBox()
    self._test_conf.setObjectName("AlertRuleConfidenceInput")
    self._test_conf.setRange(0.0, 1.0)
    self._test_conf.setValue(get_gui_float_default("alert_rules.test_conf"))
    self._test_conf.setSingleStep(get_gui_float_default("alert_rules.conf_step"))
    test_btn = self._btn("模拟触发", "BtnPrimary")
    test_btn.clicked.connect(self._on_test_rule)
    replay_btn = self._btn("历史仿真回放", "BtnSecondary")
    replay_btn.clicked.connect(self._on_replay_simulation)
    self._replay_ticket_btn = self._btn("保存为复盘工单", "BtnSecondary")
    self._replay_ticket_btn.clicked.connect(self._on_save_replay_ticket)
    self._replay_active_learning_btn = self._btn("误报送主动学习池", "BtnPrimary")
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

    filter_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    filter_row.addWidget(QLabel("开始:"))
    self._replay_start_edit = QDateTimeEdit(
        QDateTime.currentDateTime().addDays(-get_gui_int_default("alert_rules.replay_lookback_days"))
    )
    self._replay_start_edit.setObjectName("AlertRuleDateTimeInput")
    self._replay_start_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
    self._replay_start_edit.setCalendarPopup(True)
    filter_row.addWidget(self._replay_start_edit)

    filter_row.addWidget(QLabel("结束:"))
    self._replay_end_edit = QDateTimeEdit(QDateTime.currentDateTime())
    self._replay_end_edit.setObjectName("AlertRuleDateTimeInput")
    self._replay_end_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
    self._replay_end_edit.setCalendarPopup(True)
    filter_row.addWidget(self._replay_end_edit)

    self._replay_camera_combo = QComboBox()
    self._replay_camera_combo.setObjectName("AlertRuleFilterCombo")
    self._replay_camera_combo.setEditable(True)
    self._replay_camera_combo.addItem("全部摄像头", userData="")
    filter_row.addWidget(self._replay_camera_combo)

    self._replay_rule_combo = QComboBox()
    self._replay_rule_combo.setObjectName("AlertRuleFilterCombo")
    self._replay_rule_combo.setEditable(True)
    self._replay_rule_combo.addItem("全部规则", userData="")
    filter_row.addWidget(self._replay_rule_combo)

    self._replay_ticket_edit = QLineEdit()
    self._replay_ticket_edit.setObjectName("AlertRuleFilterInput")
    self._replay_ticket_edit.setPlaceholderText("工单号(可选)")
    filter_row.addWidget(self._replay_ticket_edit)
    tl.addLayout(filter_row)
    layout.addWidget(test_box)

    return w


def _make_event_panel(self) -> QWidget:
    w = QFrame()
    w.setObjectName("AlertRulePanel")
    layout = QVBoxLayout(w)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(8)

    hdr = QHBoxLayout()
    title = QLabel("实时报警事件流")
    title.setObjectName("SectionTitleNormalBold")
    hdr.addWidget(title)
    hdr.addStretch()
    clear_btn = QPushButton("清除记录")
    clear_btn.setObjectName("BtnSecondary")
    clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    clear_btn.clicked.connect(self._clear_events)
    apply_action_button_metrics(clear_btn)
    hdr.addWidget(clear_btn)
    layout.addLayout(hdr)

    self._event_log = QTextEdit()
    self._event_log.setObjectName("AlertRuleEventLog")
    self._event_log.setReadOnly(True)
    layout.addWidget(self._event_log, 1)

    stats = QHBoxLayout()
    self._stat_total = self._stat_card("总报警次数", "0", "AlertRuleMetricOrange")
    self._stat_active = self._stat_card("活跃规则数", "0", "AlertRuleMetricInfo")
    self._stat_last = self._stat_card("最近触发", "—", "AlertRuleMetricWarning")
    for s in (self._stat_total, self._stat_active, self._stat_last):
        stats.addWidget(s, 1)
    layout.addLayout(stats)

    return w


def _stat_card(self, title: str, value: str, value_object_name: str) -> QFrame:
    f = QFrame()
    f.setObjectName("AlertRuleStatCard")
    layout = QVBoxLayout(f)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(2)
    t = QLabel(title)
    t.setObjectName("MetricLabel")
    layout.addWidget(t)
    v = QLabel(value)
    v.setObjectName(value_object_name)
    layout.addWidget(v)
    f._val_lbl = v
    return f


def _btn(self, text: str, object_name: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName(object_name)
    apply_action_button_metrics(btn)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def install_alert_rule_page_panels(alert_rule_page_cls) -> None:
    for fn in [_make_rule_panel, _make_event_panel, _stat_card, _btn]:
        setattr(alert_rule_page_cls, fn.__name__, fn)


__all__ = ["install_alert_rule_page_panels"]
